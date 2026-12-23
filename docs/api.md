# Glimmer local API

Run `./run-glimmer.sh` in the project directory for a foreground server (or `./run-glimmer.sh --gguf` for the `nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF` Meta INT4 QAT suite) or `./run-glimmer.sh start` for a background server with a live log view. The server loads the model at startup and keeps it resident. The local API base is `http://127.0.0.1:8080/v1`. Use `glimmer`, `Muse-Glimmer-1.5-30B-INT4`, or the loaded GGUF model name (`Muse-Glimmer-1.5-30B-Unbound-INT4-Q4_K`) as the model ID. The service accepts Chat Completions, text Completions and a stateless subset of Responses. It supports [up to four simultaneous text sessions](serving.md). Tools run in the calling harness. Embeddings and network fetching are unsupported.

The default bind address is `0.0.0.0:8080`. For LAN clients use one of the IPv4 URLs printed at startup or the machine's hostname. HTTP is unencrypted and there is no authentication, including for engine controls. Use a trusted network or start with `--host 127.0.0.1` to limit access to this PC. Persistent HTTP/1.1 Keep-Alive and permissive CORS headers are enabled.

## Python client

If you already use the OpenAI Python package, point it at the local base URL. A placeholder key satisfies the client. No real key is needed.

```python
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local", timeout=180) as client:
    stream = client.chat.completions.create(
        model="glimmer",
        messages=[{"role": "user", "content": "Write a Python binary search function."}],
        temperature=0,
        reasoning_effort="low",
        max_completion_tokens=1024,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"draft": "auto"},
    )
    for event in stream:
        if event.choices:
            print(event.choices[0].delta.content or "", end="", flush=True)
        elif event.usage:
            print("\n", event.usage)
```

Use `extra_body={"direct": True}` for a quick text answer. Omit it for tool use. Set a long total deadline for a large uncached prompt. Streaming comments can keep an idle connection alive during prefill. They cannot extend an overall deadline. See [agent timings and setup](agents.md) for measured costs at 256K and 1M.

## Endpoints

| Method and path | Behavior |
| --- | --- |
| `GET /health` or `GET /api/status` | Model state, device, memory, queue depth, cache, draft, vision and [server-wide usage and throughput](serving.md#inspect-the-server) in `totals`. Does not load the model or reset its idle timer. |
| `GET /v1/models` and `GET /v1/models/glimmer` | Model discovery, including configured context length |
| `POST /v1/chat/completions` | Chat messages, optional media and tools, streaming or a single JSON reply |
| `POST /v1/responses` | Stateless text, media and function calls with JSON or named streaming events |
| `POST /v1/responses/input_tokens` | Count a Responses request with the same prompt template, without loading weights |
| `POST /v1/completions` | A single raw `prompt` string or one token ID array. Strings get BOS if needed. ID arrays pass through exactly. Raw output includes any generated control markup. |
| `POST /api/tokenize` or `POST /tokenize` | Supply `content` with optional `add_special`, or a full chat request. Returns `count` and `tokens`. Set `return_tokens` to false for just the count. Media expands to patch IDs without running the vision network. |
| `POST /api/engine` | Supply `{"action":"load"}`, `{"action":"unload"}`, `{"action":"clear"}` or `{"action":"context","context":1048576}`. These operations share the inference queue. Clearing invalidates prompt and visual caches. Unloading also releases CUDA resources. |

Send `Content-Type: application/json`. HTTP bodies are limited to 64 MiB, including JSON and base64 expansion. The text tokenizer accepts up to 32 MiB of UTF-8 before the token limit applies. By default, up to four independent text requests run concurrently and up to five more wait. Include the full conversation on every turn. A session key routes each request to a cache and does not substitute for previous messages.

## Responses and tool history

Send a string or an array of input items. The server operates statelessly (ignoring `store=true` and reporting `store=false`). Include prior output items when returning function results. The API accepts user, developer, system and assistant messages, text and embedded image parts, function tools, `tool_choice` (`auto`, `none`, `required`, or a named function), `reasoning.effort`, and `max_output_tokens`. The `text.format` JSON options add an instruction to the prompt and cannot enforce a schema. State references, server-managed tools, and background jobs are unsupported. The caller must verify tool names, arguments, permissions and outputs.

```python
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local", timeout=1800) as client:
    config = dict(model="glimmer", store=False, temperature=0,
                  reasoning={"effort": "low"}, max_output_tokens=512)
    history = [{"role": "user", "content": "What is the local build number? Use get_build."}]
    tools = [{"type": "function", "name": "get_build",
              "parameters": {"type": "object", "properties": {}}}]
    first = client.responses.create(**config, input=history, tools=tools)
    history.extend(item.model_dump(exclude_none=True) for item in first.output)
    for item in first.output:
        if item.type == "function_call" and item.name == "get_build":
            history.append({"type": "function_call_output", "call_id": item.call_id,
                            "output": "build 6127"})
    with client.responses.stream(**config, input=history, tools=tools) as events:
        for event in events:
            if event.type == "response.output_text.delta":
                print(event.delta, end="", flush=True)
        print(events.get_final_response().usage.input_tokens_details.cached_tokens)
```

The stream sends named Responses events, including `response.function_call_arguments.delta` with the complete parsed arguments and a final `response.completed`, `response.incomplete` or `response.failed` event. Cache hits use the same prefix comparison across Responses and Chat Completions.

## Sessions and admission

Send the same `prompt_cache_key` on successive calls for a conversation. The optional HTTP header `X-Glimmer-Session` takes precedence over this field. If supplied, `user` also partitions the key. A nonempty `user` on its own selects one session for that user. Send different keys for parallel tasks from the same user. Keep each identifier to 256 bytes or less. These are routing hints. Anyone with network access can send a key, and clients still send the full transcript. The server checks the actual input before reusing a prefix. Simultaneous requests with the same explicit key run in order.

`--parallel` accepts 1–4 text sessions (default 4). `--queue` accepts 0–64 additional waiting requests (default 5). `--ram-slots` keeps 0–8 evicted named prompts in RAM (default 5). A large request may wait for more GPU memory while another request uses a different slot. The `memory_waiting` count is part of `active`. A full queue returns HTTP 429. A request that cannot fit on its own can get HTTP 503. Media requests and engine commands wait for exclusive access. See the [serving guide](serving.md) for examples and status fields.

### Branching from a cached document

The optional Glimmer extension `prompt_cache_source` names another conversation’s input prompt. A branch arriving during an admitted long prefill can wait for the input to become available. The source can still be generating when the branch starts. Provide a distinct destination key, the same `user` scope as the source and the entire input. The server checks each token and can share full global KV pages on a compatible prefix. This is a best-effort optimization for new text sessions with paged KV. See [the client example and limits](serving.md#reuse-a-document-across-agents).

## Context size

The default is **262,144** positions including the completion. The server-wide capacity can be changed to an integer from 1 to **1,048,576**. The limit outlives an idle unload. Restarting uses the launch configuration. To request the maximum on a running instance, use the local control endpoint.

```bash
curl --silent --show-error --fail-with-body http://127.0.0.1:8080/api/engine \
  -H 'Content-Type: application/json' \
  -d '{"action":"context","context":1048576}'
```

Set `context` to `262144` to return to 256K. The returned status includes `context` and `cached_tokens`. The paged server keeps existing GPU slots in place and adjusts each slot’s limit. Shrinking drops any oversized prefix and its visual features. The model stays resident. Only `--no-paged-kv` needs a second allocation during the copy and may retire extra slots. An unloaded server records the limit without allocating VRAM.

When an edit falls outside the recent sliding window, the engine can resume from an earlier position in the matching prefix. It keeps up to 16 checkpoints of local-layer KV in host memory. Each takes 78 MiB. Checkpoints start 8,192 tokens apart. The engine preserves the three latest checkpoints and progressively doubles the spacing of older ones. The global KV stays on the GPU. A draft-enabled request may replay a further window to rebuild assistant features. `GET /api/status` reports the RAM occupied by checkpoints in `checkpoint_bytes`. The engine skips new allocations when host memory runs low. Use `--no-checkpoints` at startup to disable them, or `clear` to release the current cache.

For prompts of at least 8,192 tokens, a reply that passes 1,536 generated tokens can trigger a backup of the local KV and assistant features. This preserves the end of the prompt after the sliding window rotates. The backup uses up to 416 MiB per slot. It prefers the GPU and can use RAM when VRAM is scarce and checkpoints are enabled. The status field `host_window_bytes` reports that RAM separately. A parked prompt is checked against the new request before the engine restores any rows. Early edits can resume at the nearest compatible checkpoint.

With `--ram-cache`, a switch to an unrelated conversation can keep one alternate completed text prompt per slot of at least 8,192 tokens in system RAM. The next request uses the slot only if it can recover a longer prefix than the active GPU cache. This is useful when a harness interrupts a large job with a separate title or summary request. The server keeps no on-disk prompt cache. Status includes `ram_cache`, `ram_cache_tokens` and `ram_cache_bytes`. This setting is off by default. Anonymous requests can share a slot. Clear or manually unload to discard the saved prompts.

With `--idle-cache`, an automatic idle unload can preserve one completed text prompt of at least 8,192 tokens in RAM. This setting defaults to off. It applies to the entire local server and is most useful with a long document and a nonzero timeout. The next load restores the prompt before checking how much of the new request matches. The cache includes token IDs, KV, final prompt logits, available edit checkpoints and any assistant feature ring. At 1M this can use about 5.8 GiB. If a complete window is no longer available or the host lacks free memory, the server skips the snapshot.

`GET /api/status` reports the setting as `idle_cache` and current RAM use as `idle_cache_bytes` and `idle_cache_tokens`. During idle release, `cached_tokens` returns to zero. A manual `clear` or `unload` discards the RAM copy even if the GPU is already unloaded. A restart, a capacity below the saved length or a change to the text weight shards also invalidates the snapshot. No file is created. Visual prompts are excluded.

## Long text prefill

The HTTP server enables fast prefill and disables sparse prefill by default. Start with `--no-fast-prefill` for reference precision. Omit a field to inherit its startup value. `GET /api/status` reports both settings, `host`, `port` and any explicit effort override. An individual request never changes the server settings.

| Request | Startup | Eligible from | Effect |
| --- | --- | ---: | --- |
| `"fast_prefill": true` | `--fast-prefill` | 26,624 tokens | Quantize temporary attention operands to INT8 and FP8. By itself, this retains every global key. |
| `"sparse_prefill": true` | `--sparse-prefill` | 43,008 tokens | Experimental. Skip some older keys in 11 of the 13 global layers. Long retrieval can lose facts. |

For reference precision set **both** fields to false. Both shortcuts can change the answer. Neither changes the INT4 weights, KV storage, local attention, or decode and verification arithmetic. The decoder reads every global key, including states produced by the earlier prefill. Combining the flags applies both approximations where eligible.

The first 16,384 positions stay at reference precision. Sparse selection starts at position 32,768. Chat plans each turn independently when it reaches the minimum length in the table. It uses complete, aligned 2,048-token blocks and leaves at least 2,048 positions at reference precision before the end of each turn. Many short turns can therefore have zero eligible blocks.

For tool results only, fast prefill can use aligned groups of 128 positions if at least 512 positions are eligible. It keeps at least the last 128 positions of each result at reference precision. Sparse selection still requires full 2,048-token blocks and the longer tail. Appending a result cannot change the precision of a previous user question.

Raw Completions round the eligible end down to an 8,192-token boundary after reserving the final 2,048 positions. Image and video prompts always use reference attention. A change of mode permits reuse only up to the first block computed differently. The browser setting under **Engine → Long text prefill** applies in that tab until reload.

## Chat options

| Option | Meaning |
| --- | --- |
| `messages` | A list of `system`, `developer`, `user`, `assistant` and `tool` messages. Use plain text or arrays of content parts. |
| `fast_prefill`, `sparse_prefill` | Independent optional boolean overrides for [long text prefill](#long-text-prefill). |
| `reasoning_effort` | `low`, `medium`, `high` or `xhigh`. The server applies no override unless started with `--effort`. Requests take priority. If both omit it, the model's chat template uses `xhigh`. The browser and CLI select `medium`. |
| `direct` | Start the generated turn in the user-visible answer. Leave this off to allow the model to choose a tool. |
| `max_completion_tokens` or `max_tokens` | Positive budget including reasoning and special tokens. The first option takes precedence. Default 4,096, limited by remaining context. |
| `temperature`, `top_p`, `top_k` | Defaults 1, 0.95 and 64. Temperature zero selects the top token. Top-k zero keeps the whole vocabulary. |
| `frequency_penalty`, `presence_penalty`, `repetition_penalty` | Apply to generated text tokens. Defaults 0, 0 and 1. |
| `seed`, `current_date` | Set both for repeatable sampling and a stable chat prefix. |
| `sampler` | `auto` keeps the inverse-CDF sequence for a supplied seed and uses Gumbel-max otherwise. Use `cdf` or `gumbel` to choose explicitly. Both sample the target's top-k and top-p distribution. |
| `stop` | String or list of up to 32 stop strings of 1 to 1,024 bytes each. A matched sequence is excluded from output. |
| `draft` | `auto`, `on` or `off`. A server started with `--draft off` disables this feature. Turning it off per request skips proposals and keeps any already loaded assistant resident. |
| `draft_nodes` | Zero selects a verification budget based on context, sampling and draft probabilities. Set 4, 8, 16 or 32 to choose a fixed candidate count, subject to batch and context space. This includes the anchor. The assistant can propose up to 15 more tokens on one path. |
| `tools`, `tool_choice` | Function schemas with `auto`, `none`, `required`, or a named function object. The client decides whether to invoke a returned tool. |
| `response_format` | `text`, `json_object` or `json_schema`. The schema is included in the model prompt. Validate the result in your application because decoding is unconstrained. |
| `stream`, `stream_options.include_usage` | Stream server-sent events and optionally include usage and timings in the last event. |
| `glimmer_events` | With streaming, emit extra progress objects for the local UI. Keep false for standard SDK streams. |

Only `n=1` is supported. When `finish_reason` is `length`, a response can be incomplete or empty if reasoning consumed the budget. Increase the limit, reduce reasoning effort or use `direct`. The chat interface reports the reasoning token count and omits the private reasoning text.

In automatic mode the assistant can load during the prompt. The engine may generate the first few tokens directly while that happens. With automatic candidate count it can also propose spans from the current prompt and reuse a short replacement seen earlier in a repeated passage. A complete match can extend the next copy to 128 positions on a short prompt. The target model always verifies proposed continuations, including copied spans. A repeated prompt can use saved final logits to draw a new first token, even after changing sampling options. No previous answer is served from a response cache.

## Media

The API accepts self-contained base64 data URLs. A request can include up to 32 attachments. For example, use the following with the same local client configuration.

```python
import base64
from pathlib import Path
from openai import OpenAI

encoded = base64.b64encode(Path("sign.png").read_bytes()).decode("ascii")
parts = [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
    {"type": "text", "text": "Transcribe the sign."},
]
with OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local") as client:
    result = client.chat.completions.create(
        model="glimmer",
        messages=[{"role": "user", "content": parts}],
        temperature=0,
        reasoning_effort="low",
    )
    print(result.choices[0].message.content)
```

- Supported still images include PNG, JPEG, WebP, BMP and GIF. `max_image_tokens` defaults to 4,096. The decoder caps input resolution at 48 million pixels.
- For a video use `{"type":"video_url","video_url":{"url":"data:video/mp4;base64,..."}}`. Supported containers include MP4, MOV with an `ftyp` header, WebM, MKV, AVI and GIF. Decoding depends on the local FFmpeg build. The processor samples about two frames per second, pools frames in pairs and ignores audio. `max_frames` accepts 2 to 600. `max_video_frame_tokens` accepts 1 to 256 per pair.
- For follow-ups, include the same attachments in the message history. A digest of each input, its ordering and the media settings identify reusable projected features. A different image with the same dimensions has a different digest. Only the last matching media set is cached.
- Remote URLs and local paths are rejected by the server. Use the CLI for local file paths. The CLI accepts media up to 256 MiB per file. Decoded media is capped at 2 GiB per request.

## Function calls

Automatic drafting can predict the model's function markup after it names a declared tool. The engine can propose an empty argument list, tags for required fields and closing tags. It guesses a file argument only for a single unambiguous path near the end of the user request. Each candidate still goes through the same target sampling, penalties and stop checks. The draft never becomes a request to run a tool. Only a completed, parsed call is returned. Setting a fixed `draft_nodes` budget disables these guesses.

Supply OpenAI-style function schemas. A completed tool request carries `finish_reason="tool_calls"` and `message.tool_calls`. The function arguments are JSON strings. Check names and arguments before taking action. Append the returned assistant message and your result with `role="tool"` and `tool_call_id` set to the returned ID, then submit the whole history. [The loopback test](../tests/api.py) demonstrates this using a fixed local weather fixture.

## Timings and streaming

Non-streaming responses and the optional final usage event include `usage` and `timings`. The prompt count includes cached text and visual positions. `usage.prompt_tokens_details.cached_tokens` measures the reused prefix. `cached_visual_tokens` measures reused vision features and may overlap that prefix.

| Timing | Meaning |
| --- | --- |
| `queue_ms`, `memory_wait_ms` | Time waiting for a slot, a shared source prompt or memory. The second value is the subset spent waiting for VRAM. |
| `load_ms`, `setup_ms` | Target loading and other slot setup, including the cost of parking a displaced session. |
| `slot`, `batched_steps`, `peak_batch` | Zero-based slot, number of decode steps run with other clients, and largest target batch in sequences, including prompt steps. |
| `prompt_steps`, `batched_prompt_steps`, `batched_prompt_tokens` | Prompt passes, the subset processed with other requests and the number of input positions in those shared passes. A complete prefix hit needs zero prompt passes. |
| `first_token_ms`, `first_text_ms` | Server time through the first sample and first visible text, including queue and target load. First text is null when nothing is shown. Reasoning and stop-sequence buffering can delay text. |
| `prompt_ms`, `prompt_tokens_per_second` | Decoder prefill after tokenization and media preparation. The rate uses only positions newly evaluated and is zero on full cache hits. |
| `ram_cache_tokens` | Cached tokens restored from a named or alternate RAM snapshot. Both transfers count toward `prompt_ms`. |
| `forked_tokens`, `live_fork` | Cached tokens inherited from another session on the initial branch request. Included in `usage.prompt_tokens_details.cached_tokens`. The flag is true if the source was still generating during the copy. |
| `fast_prefill_tokens`, `sparse_prefill_tokens` | Number of prompt positions using mixed precision and sparse attention respectively, including cached positions. The counts can overlap. |
| `vision_ms` | Media processing and feature preparation. |
| `decode_ms`, `tokens_per_second` | Decode time and tokens after the first divided by that time. The timer includes first-token sampling, speculation, internal reasoning and fallback. |
| `draft_blocks`, `tokens_per_block` | Number of target verification calls and mean number of new tokens actually obtained per call. |
| `lookup_blocks`, `lookup_tokens` | Verification calls and tokens attributable to matched prompt spans, already included in the corresponding speculative totals. |
| `tool_draft_blocks`, `tool_draft_tokens` | Verification calls and tokens from predicted function markup. These also count toward the speculative totals. |
| `repeat_blocks`, `repeat_tokens` | Verification calls and tokens from repeated text or incrementing counters. Included in speculative totals. |
| `draft_ms`, `verify_ms` | Time proposing candidates and verifying them. |
| `total_ms`, `elapsed_ms` | Request processing time after queue, loading and slot setup, then the same time with all three included. Measure client time to include connection setup, request transmission and delivery. |

Stream responses use `data:` records ending in `[DONE]`. Ignore SSE comment lines starting with `:`. An idle stream sends keep-alive comments roughly every five seconds during queueing, prefill and long reasoning. A read timeout should also allow for model loading. Clients with a total deadline must allow for the whole request. Closing the connection cancels an active or waiting generation at the next cancellation check. Errors before streaming use an HTTP error status with an `error` object. Errors after streaming begins are delivered as an event.
