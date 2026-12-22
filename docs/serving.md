# Serving multiple clients on an RTX 4090

[Explore the interactive results](serving-4090.html) · [Review the measurements](#measurements-on-this-pc) · [Reproduce them](#reproduce-the-comparison)

Start in the project directory. Pick one of these commands.

| Use | Command |
| --- | --- |
| Default, 256K per request, LAN port 8080 | `./run-glimmer.sh` |
| 1M per request, same listener | `./run-glimmer.sh --context 1M` |
| Local machine only | `./run-glimmer.sh --host 127.0.0.1` |
| Two active text sessions and three waiting jobs | `./run-glimmer.sh --parallel 2 --queue 3` |
| One active session, no RAM parking | `./run-glimmer.sh --parallel 1 --ram-slots 0` |
| Resize a running server | `./run-glimmer.sh context 1M` or `./run-glimmer.sh context 256K` |

The default listener is **0.0.0.0:8080 with no authentication**. Restrict access to trusted clients. Every client that can reach this port can change engine state. The launcher loads the model, prints requests and stays in the foreground. Press Ctrl+C to stop it. For a background process see [the launcher instructions](../README.md).

## Connect the harness

Use `http://127.0.0.1:8080/v1` and model ID `glimmer`. A client on another machine needs the server's LAN address. If a client requires an API key, use a placeholder. The [API guide](api.md) covers streaming, reasoning, usage, tool calls and supported Responses fields.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Glimmer-Session: repo-17-chat-3' \
  -d '{"model":"glimmer","messages":[{"role":"user","content":"Explain the last test failure."}],"max_tokens":512}'
```

- Send the complete history each turn. Use a different stable `prompt_cache_key` for each conversation or send `X-Glimmer-Session` as above. The header takes precedence. Supplying `user` also partitions the key. A nonempty `user` on its own selects one session for that user. Send different keys for parallel tasks from the same user. Each identifier is limited to 256 bytes. The browser sends its chat ID.
- A session key selects a cache. It provides no access control. The engine checks the actual token prefix, attachments and prefill settings before reuse. Concurrent requests for the same explicit key wait in order.
- For clients without session identifiers, the server tries to recognize a long document from its opening text. Under the default paged cache, it can keep distinct documents in unused slots and replace the least recently used anonymous slot. Similar openings can select the same slot. Stable keys give more reliable reuse. The optional alternate RAM cache and fixed KV allocation retain the previous single-slot fallback.
- Set reasoning in the calling harness. The launcher supplies no effort override. Limit output to what the job needs. Input, visual positions, reasoning, tool markup and visible output share one context window. The default output budget is 4,096 tokens.
- Keep system instructions, tool definitions and prior messages stable. Append new turns to get prefix hits. Edits can change where a long message switches between mixed and reference precision. In that case the engine replays from a compatible checkpoint, even when few words changed.

### Reuse a document when the question changes

If the harness controls the message layout, give the long input a stable message of its own. Put the changing question in the next message. Keep the document at the same permission level. For example, this Chat Completions request uses two user messages.

```json
{
  "model": "glimmer",
  "prompt_cache_key": "audit-session",
  "messages": [
    {"role": "user", "content": "Repository snapshot and inspection records ..."},
    {"role": "user", "content": "Which records changed in the last revision?"}
  ]
}
```

For Responses, use the same array in `input`. Resend the document each time. For a continuing conversation, retain the earlier questions, replies and tool outputs in order. The server compares tokens and plans prefill precision separately for each message. Extending a long message can move a precision boundary and force it to restore an earlier checkpoint. A separate question keeps the document’s boundary stable.

In the [two stress runs](validation.md#switching-apis-under-sustained-load), the separate question eliminated every replay of more than 23 tokens after the first eight reads. This matters most for clients that edit the end of a large input near a change in prefill precision. A harness that already appends turns may already get this benefit.

### Reuse a document across agents

When several agents need the same repository, send the first request with a stable key such as `repo`. Once that request starts reading, send the other agents’ questions. On the first request for a new branch, send the complete history with a distinct `prompt_cache_key` and set the Glimmer extension `prompt_cache_source` to `repo`. Keep the same `user` value. Here are the extra fields for one branch.

```json
{
  "user": "team-a",
  "prompt_cache_key": "review-tests",
  "prompt_cache_source": "repo"
}
```

Use another destination key for each additional agent. Later turns need only the destination key and user. The header `X-Glimmer-Session` can replace the destination field. In the browser, **Edit from here** supplies the original chat ID for the new conversation. The engine does not return the source text or add missing messages.

This is a cache hint for a **GPU-resident text prompt**. A branch can reuse a compatible prefix of at least 8,192 tokens. The check covers tokens, model, precision and available sliding windows. The generated continuation belongs to the source session. Each branch has independent local attention, draft features, logits, sampler and output. Complete global KV pages can share physical memory. The engine copies any partially filled page before appending and detaches pages when an edit changes the prefix.

If the source is still reading the document, a new branch waits in the ordinary queue. Unrelated requests can proceed. When the source starts generating, the engine can copy the prefix between verified output blocks. It shares completed pages and makes a separate copy of the last partial page. The original session can continue writing while the new branch evaluates its own suffix. After cancellation, a waiting branch can still run on the text it supplied.

If a source is missing, incompatible, short of memory or unable to pause promptly, the request can proceed with ordinary prefill. The same applies to fixed KV allocations in separate slots. The source can be evicted like any other idle conversation. With one slot left, a branch can take over an idle source slot and retain a compatible input. The [fork test](../tests/fork.py) exercises user separation, precision changes, edits and eviction. The [live branch test](../tests/live_fork.py) exercises arrivals during prefill and decode and disconnects on either side.

## What runs together

The server accepts up to **four simultaneous text requests** and **five additional waiting jobs** by default. Use `--parallel 1` through `4` and `--queue 0` through `64` to change them. A request blocked on its own session uses waiting capacity. When all waiting places are taken, a new blocked request gets HTTP 429. A client can close its connection to cancel a queued job or interrupt inference between GPU steps. A GPU operation already in progress runs to completion.

When a slot becomes available, the server looks for a queued request that can use a long conversation still on the GPU, then one parked in RAM. This reduces eviction and transfer delays. The oldest runnable request gets its turn after at most four later admissions with the default settings. A request waiting for its own session, a shared document or memory can wait longer. The order within a session still applies when the first turn is waiting for a source document. Later work stays behind queued engine changes and media requests.

One copy of each model serves all clients. A slot owns the conversation’s KV cache, draft state, token history, sampler and pending scores. The scheduler batches assistant proposals and combines ready verification trees with short prompt chunks. A large document is read in smaller chunks while a different client decodes. Short chunks can share a target pass with decoding, including eligible mixed-precision work. Sparse indexing runs separately. One active decoder can proceed immediately. The server handles image and video requests and engine changes exclusively. A waiting control operation is a barrier for later generations.

A tool result arriving in a cached conversation gets a larger share of each interleaved pass from the start. This applies below 64K with at least 8K cached and at most 8K new tokens, outside sparse attention. It can get the next answer started sooner while slightly reducing the speed of other streams.

When several documents are being read and nobody is decoding yet, the scheduler favors the document with fewer input tokens left. It returns to arrival order when the oldest waiting reader has missed eight dispatches. This helps some clients start sooner. Large documents can still take several minutes, especially when they share the GPU with other active sessions.

A short request can also arrive **after** a document chunk has started. When memory permits, a second workspace lets it run on a higher-priority CUDA stream. The reader can pause between groups of layers to let that request finish. A tool result with up to 8,192 tokens left to read can also take a turn if it fits the workspace, uses reference precision, ends within 32K and no client is already decoding. Larger prompts still wait for their turn. New document chunks shrink when a reply is about to start. These choices reduce pauses for interactive clients, with some cost to the document read under sustained traffic.

Available VRAM can reduce concurrency. A slot reserves space for its possible output, with a small allowance for verification, and maps the physical global KV pages as needed. Four 1M limits do not guarantee room for four full histories on a 24 GiB GPU. The server can release an inactive slot or wait for an active request to finish. After image or video use, text requests can release the idle encoder weights first. Cached image features stay valid until the conversation is cleared, replaced or evicted. A request too large to admit on its own can return HTTP 503. Reduce the output budget, shorten the input or free GPU memory.

| Per-slot target KV on this GPU | Size |
| --- | ---: |
| 39 local layers, BF16 sliding rings | 156 MiB |
| Each additional stripe of 13 global layers, Q4 with FP16 parameters | 104 MiB |
| 256K full, local and global | 1,196 MiB |
| 1M full, local and global | 4,316 MiB |

The table excludes the model, assistant state and temporary buffers. The default uses CUDA virtual memory. `--no-paged-kv` allocates the entire configured cache for each resident slot. Use it on devices without the required mapping support.

Up to five evicted **named** prompts can be parked in host RAM. Use `--ram-slots 0` to disable this or select a limit up to 8. Parking requires a recoverable text prompt of at least 8,192 tokens and enough host memory. A full 1M snapshot with checkpoints can take about 5.8 GiB. `--ram-cache` separately enables one alternate document per slot. The optional `--idle-cache` saves one eligible prompt when idle unloading is enabled. Manual clear, unload and stop discard these in-memory caches.

## Inspect the server

Run `./run-glimmer.sh report` to summarize the current or most recent log. This works while the server is stopped, before another launch replaces the log. For a coding session, `./run-glimmer.sh report --min-prompt 1000 --last 20` takes the last 20 completions with at least 1,000 prompt tokens each. Supply a saved log path to read an older run or `-` for standard input.

The [report](../tools/session_report.py) counts reasoning as part of the output. It estimates the seconds spent on each request by dividing fresh tokens by the logged prefill rate and output tokens after the first by the decode rate. It adds the counts and divides by the corresponding sum of seconds. The displayed rates are rounded in the server log. The 50th and 95th percentile delays include only requests with the corresponding event. A tool call can have both a text event and a later tool-ready event.

Use `./run-glimmer.sh report --by-context` to see how performance changes as a conversation grows. The table groups requests by total prompt tokens, including cached tokens. The upper end of each range is inclusive. A dash means there were no measurements, for example when the server reused every token or the earlier version did not log a delay. The table includes both cold requests and follow-ups. Check the reuse column when comparing groups.

The report counts cold prompts, partial hits and full prompt hits separately. Check how often partial hits require more than 2,048 new tokens. A large file can explain that much input. If it happens after a small edit, look for a changed tool list, a rewritten early message or a change in the section processed at reference precision.

For aggregate throughput across concurrent sessions, take two snapshots while the server is idle. Keep the same process running throughout. Include only the workload of interest between the snapshots.

```bash
run=$(mktemp -d)
./run-glimmer.sh status > "$run/before"
# Run the workload and wait for the clients to finish
./run-glimmer.sh status > "$run/after"
./run-glimmer.sh report --between "$run/before" "$run/after"
```

Inspect the full set of counters directly with the following command.

```bash
curl -sS http://127.0.0.1:8080/health | python3 -m json.tool
```

| Status fields | Interpretation |
| --- | --- |
| `parallel`, `queue_limit`, `active`, `waiting`, `memory_waiting`, `decoding` | Limits, occupied slots, waiting tickets and slots in generation. The subset in `memory_waiting` retains its slots while waiting for VRAM. A smaller request can proceed in another slot. |
| `waiting_for_source` | Requests in the waiting queue that depend on a named source finishing its initial prefill. |
| `queued` | Total outstanding tickets, including active work. Use `waiting` for the backlog alone. |
| `slots`, `kv_bytes`, `reserved_kv_bytes` | Last published cache sizes and additional unmapped output budget. A running slot can advance between updates. |
| `cached_tokens`, `largest_cached_tokens` | The selected active or recent slot’s position and the largest cached length across GPU slots, parked prompts, alternate RAM prompts and the idle snapshot. The browser uses the largest length for the resize warning. |
| `shared_kv_bytes`, `physical_kv_bytes` | Bytes saved by mapping common pages in more than one slot, and physical target KV memory. These add up to `kv_bytes`. |
| `vision_loaded` | Whether the encoder weights are resident. Identical cached attachments can work without them. |
| `ready_steps` | GPU steps waiting in the scheduler from clients already admitted. Excludes the pass currently executing. |
| `batches`, `batched_sequences`, `peak_batch` | Shared target passes, sequences processed by those passes and peak group size. |
| `draft_batches`, `batched_proposals` | Shared assistant passes and proposals. |
| `priority_steps` | Short steps submitted while a large prompt pass was in flight. This counts scheduling decisions. It does not measure GPU utilization or time saved. |
| `parked_sessions`, `parked_bytes`, `session_evictions`, `session_restores` | Named prompts in host RAM and cumulative transitions. |
| `checkpoint_bytes`, `host_window_bytes` | RAM used for edit checkpoints and for protecting the end of long prompts during extended replies. |
| `totals.completed`, `totals.incomplete`, `totals.queue_full` | Generations completed, admitted jobs that did not finish (including disconnects), and requests rejected by the generation queue. |
| `totals.prompt_tokens`, `totals.cached_tokens`, `totals.forked_tokens`, `totals.completion_tokens`, `totals.reasoning_tokens` | Completed requests only. Prompt includes cached tokens, of which some may come from a fork. Completion includes reasoning. |
| `totals.busy_ms`, `totals.tokens_per_busy_second` | Time with at least one outstanding generation, and completed output tokens per second of this time. Overlapping jobs count once. |

The totals start at server launch. Busy time starts on admission to the queue and includes waiting, model loading, streaming and interrupted requests. Administrative work alone does not start this clock. Output counters update when a response finishes. The interval report divides the change in `completion_tokens` by the change in `busy_ms` and multiplies by 1,000. This excludes idle pauses while Magpie runs tools. Use elapsed wall time to include those pauses.

Use the [per-request timings](api.md#timings-and-streaming) for first token, first visible text, tool readiness, prefill, decode and waiting. Client time also includes request transfer and delivery. Individual token rates overlap when several requests share the GPU. The server logs distinguish an unknown route from an unknown model on HTTP 404 and omit the query string. Check the method and path in the error line. Each completion has its own request ID, and concurrent log lines can interleave.

## Measurements on this PC

These tests use one RTX 4090 at its existing 350 W limit, the official 30B INT4 model, DFlash-2 and fast prefill. They retain every global key. The inputs are synthetic and the server runs on loopback. The [interactive chart](serving-4090.html) shows per-client timings. See the [tables](benchmarks/serving/results.md) and [data notes](benchmarks/serving/README.md) for every comparison.

[Four long documents](#four-independent-long-documents) · [Nine callers](#nine-simultaneous-callers) · [32K to 1M](#one-client-as-the-context-grows) · [Agent tasks](#agent-tasks) · [Shared documents](#multiple-clients-reading-the-same-document) · [New arrivals](#arriving-during-a-long-prefill) · [GPU memory](#gpu-memory-and-power)

### Independent clients

Each client gets a separate document, session key and task. One client writes Python. The second writes SQL. A group of four adds TypeScript and a sampled JSON task. The initial prompts are near 16,384 tokens each. Every request generates 256 tokens. The previous server kept one conversation on the GPU. The current serial control uses the new server with all conversations already cached.

| Clients | Previous repeat | Current serial | Current together | Together after edits | Edited first text p50 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 298.3 | — | 301.2 | 241.6 | 18.69 ms |
| 2 | 86.3 | 294.8 | 463.8 | 394.6 | 21.78 ms |
| 4 | 67.7 | 264.1 | 509.4 | 449.5 | 28.87 ms |

Rates in the middle four columns are **total output tokens per second of group wall time**. Four simultaneous clients delivered **1.93×** the throughput of the current serial control. The individual streams share that throughput. On the previous server, two clients reused 25% of prompt tokens and four clients reused none. The current repeat rounds kept all prefixes. The two edit rounds added 20–23 tokens each. A separate serial replay verified the edits.

Starting with four empty caches, the median wait for first text was **9.93 seconds** and the slowest client waited **14.01 seconds**. The group delivered 68.8 output tok/s including that first document read. Across three fully cached rounds the median first text was 1.09 ms and the maximum was 1.58 ms. This benchmark measures the interval from starting the HTTP request to receiving visible text.

### Four independent long documents

Each independent 261K prompt had its own target KV cache. Together the caches used 4,784 MiB. The four-client output rate for three repeat rounds reached **381.7 tok/s**, compared with **197.6 tok/s** in the serial control. Individual request rates ranged from 95.6 to 116.5 tok/s. The median time to first text on repeat was 7.7 ms. Two rounds of edits produced **326.1 tok/s** and a median of 85.7 ms to first text. The slowest edit took 96.9 ms to start.

With cold prompts the scheduling order affects who gets an answer first. The control below already had four slots and batching. It took chunks from waiting readers in arrival order. The current scheduler gives preference to shorter remaining inputs with a limit of eight skipped passes. The four middle columns give time to first text in seconds, sorted by arrival of that text.

| Input per client | Scheduling | Earliest | Second | Third | Last | Total seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 12K, 32K, 64K, 128K | Arrival order | 6.93 | 20.80 | 32.90 | 47.85 | 48.94 |
| Same four | Current | 3.93 | 13.19 | 29.87 | 47.06 | 48.14 |
| Four near 261,120 | Arrival order | 223.80 | 223.84 | 225.02 | 225.12 | 227.35 |
| Same four | Current | 132.72 | 136.72 | 227.70 | 229.19 | 230.52 |

With the four large inputs the first two clients saved about 90 seconds each. The last client waited about four seconds longer. Each group generated the same replies as its control.

A different mix also fit. One input used 1,047,554 positions and three others used about 16K each. The small prompts reached first text after 5.34, 7.72 and 12.13 seconds. The long one took 417.70 seconds. Repeating all four gave 365.0 tok/s combined against 217.4 in serial. Editing each prompt gave 317.8 tok/s with 27.5 ms median to first text and an 87.8 ms maximum. Running four independent million-token prompts would require more GPU memory than this card has.

### Nine simultaneous callers

Nine independent clients each supplied about 24,576 tokens and requested 128 output tokens. Four slots worked on requests while five requests waited. The test checked all nine answers and the server’s token counters. A separate overload check confirmed that a tenth request received HTTP 429 while all nine places were occupied.

| Parked prompts allowed | Repeat reuse | Repeat output tok/s | First text p50 | Slowest first text | Most parked RAM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 55.56% | 50.3 | 2.27 s | 22.74 s | 1,496 MiB |
| 5 (default) | 100% | 352.9 | 0.94 s | 2.31 s | 3,741 MiB |

Both configurations had to read all nine documents on the first pass. With five RAM slots the median time to first text was 28.87 s on that pass. Each configuration then ran two repeat bursts. With only two parked prompts, some requests had to read the document again. The order in which conversations return affects which ones can reuse their prompts. RAM use depends on document length and checkpoints. The table shows parked bytes sampled at the end of each burst, excluding active slots.

The server also favors a queued request whose prompt is already on the GPU. In a separate comparison, both policies used five RAM slots and kept all prefixes across seven repeat bursts. The new policy served 22 of 63 requests from the GPU cache, up from 9 in strict arrival order. Median queue time fell from 883 to 762 ms and combined output rose from 348 to 364 tok/s. The slowest first response was about 2.52 s either way. A waiting client can lose at most four admissions to this preference with the default settings.

### One client as the context grows

Each size starts with a fresh cache and a loaded model. The [ledger workload](../tests/linked_records.py) uses seed 31415. Each size has 24 single lookups, 24 linked lookups and 24 ordered triples. A numeric pass allows the question’s identifiers before the correct numbers. Exact scoring also requires the requested output format.

Prefill measures server time to process the first prompt. Code, sampled text and the combined mix use **decode tokens per second**, excluding the first token. The mix divides total timed tokens by total decode time across three greedy code tasks and five sampled tasks. The edit and repeat columns give median client time to first visible text, including sending the entire history. An edit evaluates 32–42 new tokens. Repeating the exact prompt can reuse the last logits.

| Window | Cold input | Cold time | Prefill | Code | Sampled | Mix | Edit | Repeat | Numeric | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K | 32,137 | 5.41 s | 5,943 | 294.6 | 127.0 | 162.0 | 21.3 ms | 0.9 ms | 68/72 | 57/72 |
| 64K | 64,837 | 11.23 s | 5,772 | 279.6 | 129.7 | 163.8 | 23.5 ms | 1.2 ms | 71/72 | 52/72 |
| 128K | 130,217 | 24.48 s | 5,319 | 226.1 | 116.2 | 143.7 | 27.9 ms | 1.9 ms | 70/72 | 53/72 |
| 256K | 261,597 | 56.50 s | 4,630 | 232.9 | 107.8 | 135.7 | 37.9 ms | 3.4 ms | 68/72 | 52/72 |
| 512K | 523,717 | 142.47 s | 3,676 | 201.0 | 99.7 | 123.6 | 54.5 ms | 5.3 ms | 70/72 | 51/72 |
| 768K | 785,837 | 257.98 s | 3,046 | 171.7 | 88.6 | 109.2 | 71.8 ms | 7.5 ms | 69/72 | 47/72 |
| 1M | 1,047,957 | 403.48 s | 2,597 | 162.9 | 85.3 | 105.3 | 87.9 ms | 10.0 ms | 71/72 | 42/72 |

All 56 streamed answers, finish reasons and token counts matched with drafting enabled and disabled. Each mode generated 20,772 tokens. With drafting off the mix ran at 60.3 tok/s near 256K and 50.4 at 1M. Drafting helps most when the assistant can predict a large part of the next block. The small variation in code speed from one size to the next also reflects changes in the generated answers.

| Compared with the previous server | 256K | 1M |
| --- | ---: | ---: |
| Cold input tok/s | 4,347 → 4,630 | 2,295 → 2,597 |
| Cold prefill time | 60.18 → 56.50 s | 456.53 → 403.48 s |
| Edited first text | 43.88 → 37.90 ms | 104.09 → 87.87 ms |
| Exact repeat first text | 3.50 → 3.37 ms | 10.23 → 10.05 ms |
| Mixed decode tok/s | 133.8 → 135.7 | 104.3 → 105.3 |

Cold throughput improved by 6.5% at 256K and 13.2% at 1M. These runs fall short of 6,000 and 3,000 input tok/s respectively, and 256K edit latency remains above 30 ms. The largest gains come from avoiding a second document read and processing requests together. Solo decode gains on these examples were small. Reading earlier keys for a new query still costs more as the document grows.

All 144 retrieval responses at 256K and 1M matched the previous build. Across the seven sizes, 487 of 504 answers passed the numeric check and 354 matched the exact format. The ledger has distractors, but a single synthetic dataset cannot establish general retrieval accuracy.

A separate [growth test](../tests/workloads.py) expanded one session from 32K to 128K and then 255K. The last expansion reused 122,880 positions and processed 138,248 tokens in 33.82 s, down from 36.60 s. At that point 32–40 new tokens took 36.63 ms to first text, down from 42.41 ms. All 24 pairs matched the previous server. When a long message grows, changes to the region processed at reference precision can require replay from an earlier checkpoint.

### Agent tasks

The two synthetic sessions stream through the local API, including tool handling and reasoning. The coding session uses medium effort and temperature 0.7. The larger session uses low effort and greedy decoding. Times exclude file creation and the harness’s own processing. The arrows show the previous server followed by this build.

| One client | Calls | Input range | Reuse | Generated | Decode tok/s | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Six file reads with generated code | 12 | 17,163–34,385 | 88.7% | 7,373 | 341.6 → 345.7 | 27.85 → 27.46 s |
| Four file reads with a large document | 8 | 200,740–255,453 | 85.1% | 382 | 407.0 → 411.0 | 59.19 → 55.90 s |

All 20 answers matched. Most of the change on the larger task came from reading input. The first tool became available in 40.69 s, down from 42.71 s. Tool results with 1,099, 4,176, 16,471 and 32,859 new tokens took 0.47, 1.25, 4.28 and 8.68 seconds to first text. The median wait for later tool calls went from 181 to 177 ms. On the coding task the median went from 396 to 399 ms. Differences of a few milliseconds on one run can reflect timing noise.

### Four coding clients

The [coding clients](../tests/coding_clients.py) have independent repositories, session keys and sampling seeds. Each makes twelve calls and reads six files. The serial and concurrent groups both start with empty prompt caches. The four clients produced the same 48 replies and 31,527 tokens in either order, with 88.8% prompt reuse.

| Service | Wall time for all four | Combined output tok/s | Follow-up tool ready | Result first text | Typical p95 gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| One after another | 116.78 s | 270.0 | 391 ms | 1.51 s | 20.5 ms |
| All at once | 70.76 s | 445.6 | 664 ms | 3.42 s | 33.9 ms |

Concurrency cut the time for the whole group by **39%**. Each client shared the GPU with the others, so it usually waited longer for a particular tool call or answer. The last three columns are medians. Tool timing excludes each session’s initial repository read. First text includes any reasoning before the first visible content on the file-result turns. The [interactive timeline](serving-4090.html) shows each request.

### A Pi client with a file tool

An [isolated Pi session](../tests/pi_client.py) sends a synthetic registry and asks for the local build identifier. It must call the read tool exactly once on the right file and return the right value. The [test record](benchmarks/serving/verification.json) includes both requests. Total time includes the client process, file read, prompt processing and both responses. The follow-up column measures server time to first visible text after Pi sends the tool result.

| API | First input | Cold tok/s | Follow-up cached | New | Follow-up first text | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat Completions | 34,045 | 5,952 | 34,046 | 89 | 71.2 ms | 6.18 s |
| Responses | 34,045 | 5,957 | 34,046 | 89 | 70.6 ms | 6.17 s |
| Chat Completions | 236,275 | 4,809 | 236,276 | 89 | 117.5 ms | 49.76 s |
| Responses | 236,273 | 4,784 | 236,274 | 89 | 116.8 ms | 50.18 s |

### Multiple clients reading the same document

The [sharing example](#reuse-a-document-across-agents) lets each client ask its own question. The first test starts from an idle, already processed ledger. Three agents submit separate questions and get private conversation slots. After the first agent, they process only 33, 32 and 40 new tokens. All four clients then repeat and edit their questions. Each reply uses 384 output tokens.

| Window | Shared prefix | Last of three to see first text | Target KV saved | Four serial tok/s | Four simultaneous tok/s | Four edited tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256K | 261,572 | 207 ms | 2,808 MiB | 205.1 | 376.9 | 285.1 |
| 1M | 1,047,932 | 507 ms | 12,168 MiB | 138.8 | 200.9 | 173.3 |

The first two rates use exact repeats. The third includes the cost of evaluating the changed text. Even when an input is shared, each client has to read the earlier keys during generation. With four edited branches the median first text took 82.5 ms at 256K and 199.3 ms at 1M.

In a second test, the other three requests arrived during the original read. Each waited for that read to finish. The group time below starts when the first request is submitted and ends when the last of the four answers finishes.

| Window | Sharing | Positions evaluated | Last first text | Group time | Physical target KV |
| --- | --- | ---: | ---: | ---: | ---: |
| 256K | Off | 1,046,429 | 229.44 s | 232.29 s | 4,784 MiB |
| 256K | On | 261,713 | 56.66 s | 60.66 s | 1,976 MiB |
| 1M | On | 1,048,073 | 404.35 s | 411.86 s | 5,096 MiB |

At 256K the four answers finished **3.83× as fast** with sharing. At 1M the four requests supplied 4,191,869 tokens combined. The 1M control uses solo answers for comparison because four independent copies exceed the available GPU memory. At both sizes the streamed output hashes, lengths and finish reasons matched the independent runs. These cache sizes cover target keys and values. Weights, assistant state and scratch occupy additional VRAM.

### Reading input while another client is generating

Each row compares a scheduler change on the same requests. The active clients start with 16K cached prompts. The first two rows generate one answer each. Sustained clients request another answer as soon as the last one finishes, until the new document finishes. The rate combines output from the active clients. The gap is the largest per-reply 95th percentile pause between visible stream events. One event may contain multiple tokens.

| New work | Other clients | Active output tok/s | Gap | New work first text |
| --- | ---: | ---: | ---: | ---: |
| Read 64K | 1 | 163.9 → 300.8 | 49 → 26 ms | 13.23 → 12.80 s |
| Read 64K | 3 | 206.2 → 368.0 | 85 → 57 ms | 15.16 → 13.73 s |
| Read 32K | 1 sustained | 169.3 → 219.5 | 53 → 52 ms | 12.85 → 13.43 s |
| Read 32K | 3 sustained | 271.0 → 359.6 | 85 → 73 ms | 10.90 → 10.59 s |
| Add 4K after 24K | 1 | 288.3 → 280.4 | 27 → 28 ms | 2.42 → 1.41 s |
| Add 4K after 24K | 3 | 536.1 → 530.9 | 35 → 32 ms | 2.10 → 1.23 s |
| Add 32K after 228,000 | 1 sustained | 148.1 → 172.4 | 82 → 62 ms | 16.75 → 19.27 s |

For the first four rows the control alternates separate prefill and decode passes. The new scheduler can combine them. The 4K file tests compare small initial chunks with larger chunks for cached file results. The last test compares larger chunks near the end of a long context with the current smaller ones. They reduce pauses for the other client at the cost of a slower document read. Each pair ran twice except the last, which ran once. The [control notes](benchmarks/serving/README.md) identify the builds.

### Arriving during a long prefill

Eight separate uncached requests arrived at intervals while another client read a 261,124-token document. Each short request generated 64 tokens. The first control made short requests wait for the running pass. The second could already give short calls priority, but made the longer input wait. Both comparisons use the same answers. Each row shows medians across the eight requests, plus the wall time of the background document.

| Arriving input | First text | Longest event gap | Total time | Document time |
| ---: | ---: | ---: | ---: | ---: |
| 204 | 471 → 64 ms | 454 → 22 ms | 1,252 → 289 ms | 59.60 → 58.81 s |
| 5,314 | 2,139 → 883 ms | 55 → 36 ms | 2,545 → 1,118 ms | 66.29 → 65.58 s |

Giving short requests a turn on a higher-priority stream reduced their wait. The background job had similar completion times in these single runs. The stream needs a free execution slot and scratch memory. A client waiting behind four occupied slots still waits for admission.

### Sampling and highly repetitive output

The [sampling check](../tests/wide_sampling.py) sends a fully cached 32K coding request with temperature 0.75 and top-p 0.95. At top-k 0 the candidate pool starts with the whole vocabulary. Median Gumbel decode speed across three rounds improved from 240.0 to 261.8 tok/s with no frequency penalty and from 230.5 to 260.4 tok/s with a 0.07 penalty. Inverse-CDF sampling went from 207.5 to 225.2 tok/s. With top-k 64, Gumbel sampling and no penalty, throughput changed less, from 283.5 to 286.4 tok/s. Replies matched their respective controls for each setting.

The [repetition test](../tests/repetition.py) generated 2,023–2,739 tok/s on three short, strongly patterned tasks with automatic drafting. Each answer matched the output produced with drafting disabled. For a longer explanation followed by a duplicate function, automatic proposals reached 487.5 tok/s and the assistant alone reached 421.5. These tasks reward highly predictable continuations. Use the agent and mixed results above for ordinary work.

### Editing a question under load

Eight independent clients alternated between Chat Completions and Responses, with a ninth client disconnecting once per round. Each test used the same question revisions and user-level text, with a different message layout. The documents were deliberately sized near multiples of 4K. This makes moving a precision boundary more likely than in an arbitrary conversation. First-text times here come from the server log and include waiting. Busy time counts overlapping requests once.

| Question placement | Positions evaluated | Prompt reuse | First text p50 | First text p95 | Busy time | Output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [End of the document message](benchmarks/serving/soak-rates.txt) | 2,054,075 | 93.58% | 2.13 s | 10.02 s | 758.55 s | 75.6 |
| [Separate user message](benchmarks/serving/soak-separate-rates.txt) | 262,051 | 99.18% | 0.91 s | 1.65 s | 276.97 s | 207.0 |

Each layout completed 1,024 requests and generated 57,344 tokens. Each had eight cold reads, 289 full prompt hits and 727 partial hits. With one message, 249 partial hits processed 4,091–8,210 new tokens. With two messages, all partial hits processed 7–23 new tokens. This reduced busy time by 63.5% on this workload. The [two-message example](#reuse-a-document-when-the-question-changes) shows the API fields. Changing message boundaries can change the generated reply, so each run has its own sequential answer checks.

### GPU memory and power

A separate read-only [GPU sample log](benchmarks/serving/gpu-samples.json) tracks the whole card at one-second intervals. Free VRAM includes the effects of other desktop applications. The minimum in a sample can miss short spikes. The power and SM clock columns show medians during samples with at least 90% GPU utilization. The configured power limit stayed at 350 W throughout.

| Test | Lowest free VRAM | Power | SM clock |
| --- | ---: | ---: | ---: |
| 32K ledger | 7,335 MiB | 343 W | 2,685 MHz |
| 256K ledger | 4,397 MiB | 349 W | 2,550 MHz |
| 1M ledger | 1,949 MiB | 349 W | 2,190 MHz |
| Four separate prompts near 261K | 1,111 MiB | 349 W | 2,190 MHz |
| One near 1M and three near 16K | 913 MiB | 349 W | 2,175 MHz |
| Four branches of one 1M document | 915 MiB | 349 W | 2,190 MHz |

Fitting the weights leaves room for a variable amount of KV cache and scratch. The GPU can still be near its power limit while memory is available. With only about 1 GiB free in some of these tests, larger output budgets, the vision tower or extra desktop use can cause a request to wait for memory. The results describe this desktop configuration. No GPU settings changed during the comparison.

## Reproduce the comparison

Use the project directory and an up-to-date `build/glimmer`. Leave the production model unloaded. The tests start and stop private loopback servers. They require Python 3.11+ and use the standard library. Keep the GPU free of other compute workloads. Each output directory must be new or empty.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8

# Default comparison of 1, 2 and 4 clients plus a coding session
quick=$(mktemp -d)
python3 -B tools/bench_serving.py --out "$quick"
python3 -B tools/serving_report.py "$quick/final-serving.jsonl"
python3 -B tools/agent_report.py "$quick/final-coding.jsonl"

# Nine different clients with two or five prompts parked in RAM
burst=$(mktemp -d)
python3 -B tools/bench_serving.py --cases burst burst-5 --out "$burst"
python3 -B tools/serving_report.py "$burst/final-burst.jsonl" "$burst/final-burst-5.jsonl"

# Only the 256K ledger and shared-prefix test
ledger=$(mktemp -d)
python3 -B tools/bench_serving.py --cases 256k shared-256k --out "$ledger"

# Seven empty-cache runs, including retrieval and paired stream checks
levels=$(mktemp -d)
python3 -B tools/bench_serving.py --cases 32k 64k 128k 256k 512k 768k 1m --out "$levels"

# All groups, including several cold million-token passes
full=$(mktemp -d)
python3 -B tools/bench_serving.py --full --out "$full"
```

The [benchmark runner](../tools/bench_serving.py) lists the exact test arguments in `CASES`. It records the executable and result hashes for each group, keeps diagnostics in separate logs and marks unfinished output with `.partial`. A full run writes `results.md` and an offline `serving-4090.html` after comparing the replies with the [archived controls](benchmarks/serving/README.md). This checks repeatability with the pinned checkpoints and sampling settings on this GPU. Another platform or a different precision choice could change answers.

If a full run is interrupted, keep the same build and use the same output directory. The command below checks the completed groups against `runs.jsonl`, preserves any unfinished attempt in a `previous-*` subdirectory and resumes at the first missing group.

```bash
python3 -B tools/bench_serving.py --full --resume --out "$full"
```

To check the saved files and build the chart without using the GPU, run the command below. It reads only the logs under `docs/benchmarks/serving` and the HTML template.

```bash
python3 -B tools/serving_results.py --html build/serving-4090.html > build/serving-results.md
```

The [validation guide](validation.md#concurrent-serving) covers output comparisons, queue limits, cancellation, page sharing and RAM recovery. The [agent setup guide](agents.md) includes the Pi configuration, timeout advice and earlier reference runs.

