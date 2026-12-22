# Running Glimmer behind a coding agent

For a coding session on this RTX 4090, use **256K, automatic drafting and fast prefill**. This keeps every global key. The first request pays for the repository. Subsequent questions and tool results can reuse the shared beginning of the request. For especially sensitive retrieval, use the reference setting described below.

## Start the local server

```bash
cd ~/Developments/glimmer-engine
./run-glimmer.sh start --detach
./run-glimmer.sh status
```

The launcher builds as needed and loads the model before reporting readiness. Run `./run-glimmer.sh logs` to watch requests. Use `./run-glimmer.sh` for a foreground server or `./run-glimmer.sh start` to follow the background server's log in a terminal. Apply new startup options with `./run-glimmer.sh stop` followed by the new start command when no requests are active.

| Harness setting | Value |
| --- | --- |
| API base | `http://127.0.0.1:8080/v1` |
| Model | `glimmer` |
| API key if required | `local` |
| Protocol | OpenAI Chat Completions or [stateless Responses](api.md#responses-and-tool-history) |
| Window including output | 262,144 by default. Use `./run-glimmer.sh context 1M` for 1,048,576 and update the harness too. |
| Reasoning | Set in the harness on each request. Use `reasoning_effort` for Chat or `reasoning.effort` for Responses. Omit `direct` for tool use. |
| Streaming | Enable it. Set the total request timeout above the longest prefill and answer combined. |

The default listener is `0.0.0.0:8080` with up to four active text sessions and five waiting requests. Send a stable `prompt_cache_key` or `X-Glimmer-Session` per conversation. The [serving guide](serving.md) explains routing, memory limits and throughput measurements. For LAN clients replace `127.0.0.1` with the server's LAN IPv4 address. The placeholder key provides no authentication. Anyone with access to the port can submit requests and change engine state. Use `--host 127.0.0.1` for a private listener. The server never executes a returned function. The harness controls tool permissions. Validate arguments there. Do not put a real provider key into a local profile.

Use `./run-glimmer.sh context 256K` to switch back. A live prefix survives a successful change if it still fits. The total includes the prompt template, tool schemas and results, reasoning, attachments and response. A full 262,144-token input leaves no space for the next token at 256K.

### Pi

[Pi's provider configuration](https://docs.pi.dev/latest/models-configuration) accepts the [local example](../tools/pi-models.json). Merge the `glimmer-local` member into the existing `providers` object of `models.json` in your Pi agent directory. The example uses Chat Completions. For Responses use `"api": "openai-responses"` and remove the Chat Completions `compat` settings. Keep `contextWindow` in sync with the server. Select the profile with `pi --model glimmer-local/glimmer --thinking low`.

To test the harness without changing your profile, use [the isolated Pi test](../tests/pi_client.py) after unloading the normal server. It launches a temporary server and a disposable checkout, permits only the read tool, supplies no provider credentials and checks the reported build name. It also checks that the second call reused the first prefix.

### Keep the conversation fast

- For several agents working on the same repository, start one request with a named session. Once it starts reading the document, let each new branch request that session as its [prompt cache source](serving.md#reuse-a-document-across-agents). Keep the full input in each request. The server can reuse document prefill and share global KV pages.
- If you control message layout, [keep a large document in its own message](serving.md#reuse-a-document-when-the-question-changes). Append the question separately. In the [stress test](serving.md#editing-a-question-under-load), this prevented short edits from changing the document’s prefill precision.
- Put the stable instructions and large documents first. Keep the order and wording of the function schemas stable. Append each new user question or tool result. A changing date, reasoning level or system prompt near the beginning can invalidate almost the entire prefix.
- Send the history with each request. Preserve tool call IDs, names and arguments. The Responses adapter accepts prior output items in the new input with `store=false`. It has no stored response IDs.
- Enable `stream_options.include_usage` on Chat Completions. Inspect `usage.prompt_tokens_details.cached_tokens` and subtract it from `usage.prompt_tokens`. The difference is the amount of new input. `timings.prompt_ms` reports the model work on it. The [API guide](api.md#timings-and-streaming) separates reasoning, time to first text and decode.
- Assign separate session keys to different projects. The server keeps up to five evicted named prompts in RAM. For an anonymous client, `--ram-cache` enables an extra alternate prompt per slot. In a [261,628-token reference run](benchmarks/ram-256K.jsonl), restoring the document after an unrelated request took a median **80 ms to first text** across three interruptions. A fresh read took 98.7 s.
- Weights stay resident by default. Add `--idle-timeout 600` to release VRAM after ten idle minutes and `--idle-cache` to keep one text prompt in RAM through automatic unload. These options are independent of `--ram-cache`. A million-token snapshot with checkpoints can occupy about 5.8 GiB of RAM. Manual unload, clear and stop discard snapshots.
- For reference arithmetic send `"fast_prefill": false, "sparse_prefill": false` or start with `--no-fast-prefill`. Changing precision can require replay. Media always uses reference attention.

## Measurements on this PC

See the [current serving measurements](serving.md) for simultaneous requests and the comparison against the original server. The following single-client results are retained for reference.

Results use one 350 W RTX 4090, Meta's trained INT4 checkpoint and the DFlash-2 assistant. Each timing is for a single client. All inputs below are synthetic and local. The machine, validation limits and build instructions are in [validation](validation.md). [Explore the chart](context-4090.html) or run the commands below.

### A real Pi client

Pi 1.10.0 read a synthetic 235,006-token registry, asked its read tool for `build_info.py`, received the file and returned `sundial-6127`. The wall timer includes the Pi process and local file read. The temporary server had already loaded the target. A temporary path can change the prompt length slightly.

| Profile | First input | Second call reused | Second call new | Complete run |
| --- | ---: | ---: | ---: | ---: |
| [Reference](benchmarks/pi-reference.txt) | 236,274 | 236,275 | 89 | 84.99 s |
| [Fast](benchmarks/pi-fast.txt) | 236,273 | 236,274 | 89 | 54.56 s |

### Four tool calls over Chat Completions

[The test](../tests/agent_loop.py) starts with a 200,740-token request. It asks for four Python files in successive turns, ending near 255K. It checks each name, path, label and cache hit. The requested tool uses in-memory fixtures. Timing includes loopback transport, JSON, template rendering, prefill, generation and any reasoning. It excludes generating the fixture contents. The runs use temperature zero and low effort.

| Turn | File returned | Reference wait for tool | Fast wait for tool | Reference wait for first text after file | Fast wait for first text after file |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,013 | 66.231 s | 42.934 s | 0.634 s | 0.476 s |
| 2 | 4,089 | 0.252 s | 0.219 s | 2.192 s | 1.316 s |
| 3 | 16,384 | 0.197 s | 0.193 s | 8.565 s | 4.669 s |
| 4 | 32,772 | 0.216 s | 0.220 s | 18.716 s | 9.568 s |

The eight requests took [97.03 s at reference precision](benchmarks/agent-reference.jsonl) and [59.62 s with the faster engine](benchmarks/agent-fast.jsonl). Each is one complete session. These are end-to-end comparisons across builds, so the differences include kernel and cache changes.

### Fresh input and streaming

The first question in each [linked-record run](../tests/linked_records.py) has zero cached positions. Prefill time excludes model loading, tokenization and output. Reusing that ledger, the [streaming test](../tests/workloads.py) runs eight independent continuations twice each. The two runs alternate the order of drafting off and automatic drafting. For each pair, output hashes and lengths must match. Each continuation has a 384-token budget with a direct text answer and a fixed seed. This isolates generation speed from reasoning. Use the tool timings above for actual agent behavior.

| Input | Reference prefill | Fast prefill | Fast input tok/s | Draft off tok/s | Auto tok/s | Auto code tok/s | Auto sampled tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 261,597 | 98.59 s | 61.56 s | 4,250 | 61.7 | 129.5 | 201.7 | 106.1 |
| 1,047,957 | 892.95 s | 468.86 s | 2,235 | 51.6 | 99.5 | 161.0 | 80.5 |

Decode rates divide the total timed tokens after the first by the summed decode times. Three code prompts use greedy decoding and five other prompts use temperature 1. The exact input length changes slightly with each question. [Paired streaming data](benchmarks/ledger-decode.jsonl) includes each client timing, token count, draft acceptance and response hash.

| Ledger | Median first text, 32–42 new tokens | Median first text, exact replay | Median of eight within-stream P95 gaps with auto |
| ---: | ---: | ---: | ---: |
| 261,597 | 43.04 ms | 3.84 ms | 22.36 ms |
| 1,047,957 | 101.18 ms | 9.95 ms | 30.47 ms |

The client starts timing before sending the HTTP request. Each first-text column includes eight calls across both draft settings. The replay column is a repeat with no new input. These medians do not predict how quickly a model will finish reasoning or choose a tool.

## Retrieval

All rows use the same generated ledgers and seed 31415. Each has 24 single lookups, 24 two-step lookups and 24 questions requesting three values. The numeric check allows a repeated question ID before the right sequence. Exact match requires just the requested numbers separated by spaces. Both measures matter to a harness that parses model output.

| Input | Method | Input tok/s | Single | Linked | Triple | Numeric | Exact |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 261,597 | [Reference](retrieval/heldout-256K-full.jsonl) | 2,653 | 24 | 21 | 24 | 69/72 | 51/72 |
| 261,597 | [Fast](retrieval/heldout-256K-fast.jsonl) | 4,250 | 24 | 23 | 24 | 71/72 | 56/72 |
| 261,597 | [Sparse](retrieval/heldout-256K-sparse.jsonl) | 4,231 | 23 | 22 | 20 | 65/72 | 39/72 |
| 1,047,957 | [Reference](retrieval/heldout-1M-full.jsonl) | 1,174 | 24 | 22 | 23 | 69/72 | 47/72 |
| 1,047,957 | [Fast](retrieval/heldout-1M-fast.jsonl) | 2,235 | 24 | 22 | 24 | 70/72 | 49/72 |
| 1,047,957 | [Sparse](retrieval/heldout-1M-sparse.jsonl) | 2,616 | 21 | 9 | 12 | 42/72 | 13/72 |
| 1,047,957 | [Sparse + fast](retrieval/heldout-1M-joint.jsonl) | 4,119 | 18 | 9 | 8 | 35/72 | 9/72 |

**Use full key coverage for retrieval.** Dropping older keys was particularly harmful to multi-step and multi-value questions in the 1M ledger. The sparse-only runs used an earlier checkpoint-aligned policy. Fast prefill alone kept all keys and changed some answers. A difference of one or two successful cases on a single synthetic ledger is insufficient evidence for a quality improvement. These tests do not measure general coding ability.

## Reproduce

Run these commands from the project directory with the GPU available. Tests launch their own server on a temporary loopback port. The ledger commands use a new directory because `--decode-log` creates a new file each time. A fresh 1M test takes several minutes.

```bash
./run-glimmer.sh unload
out=$(mktemp -d build/agents.XXXXXXXX)
python3 -B tests/agent_loop.py > "$out/reference.jsonl"
python3 -B tests/agent_loop.py --fast-prefill > "$out/fast.jsonl"
python3 -B tools/agent_report.py "$out/reference.jsonl" "$out/fast.jsonl"
python3 -B tests/pi_client.py --prefix 235000 --fast-prefill
python3 -B tests/pi_client.py --api responses --prefix 235000 --fast-prefill
for n in 256K 1M; do
    python3 -B tests/linked_records.py --context "$n" --seed 31415 --count 24 \
        --fast-prefill --decode-log "$out/decode-$n.jsonl" > "$out/ledger-$n.jsonl"
done
cat "$out/decode-256K.jsonl" "$out/decode-1M.jsonl" > "$out/decode.jsonl"
python3 -B tools/workload_report.py "$out/decode.jsonl"
python3 -B tools/retrieval_report.py --paired docs/retrieval/heldout-*.jsonl
```

The two Pi commands require the Pi CLI. The remaining tests use Python's standard library. For the separate reference sweeps and edits, see [context benchmarks](context.md#reproduce).

## Meta's tools

Meta publishes [Muse Inference](https://dev.meta.ai/docs/muse-glimmer/muse-inference), a local inference engine with agent launch integrations. The [Glimmer reference agent](https://github.com/meta-models/meta-oss-cookbook/blob/main/muse-glimmer/agentic-fundamentals/README.md) is a small code review example using Hugging Face weights. The [Muse Code SDK](https://github.com/meta-models/muse-code-sdk) drives the Muse Code host. This project serves its own CUDA runtime and the Pi test uses this server directly.
