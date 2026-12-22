# Glimmer

A local API server for **Muse Glimmer 1.5 30B** on a single RTX 4090. Its C++20 engine runs text, image and video inference with CUDA. It reads Meta’s packed INT4 safetensors directly and uses the optional DFlash-2 assistant for faster generation. It also includes a browser chat and a terminal client.

The default context is **256K** (262,144 positions). Select **1M** (1,048,576 positions) without restarting. The budget includes the chat template, attachments, reasoning and reply.

## Start the API for a coding agent

```bash
cd ~/Developments/glimmer-engine
./run-glimmer.sh
```

This starts the server in the foreground with live logs. It listens on **`0.0.0.0:8080`**, loads the INT4 model into the GPU at startup and keeps it resident. Fast prefill and automatic drafting are enabled. Press Ctrl+C to stop the foreground server.

For a background server use `./run-glimmer.sh start`. In a terminal this follows the log automatically. Ctrl+C closes the log view and leaves the background server running. Use `./run-glimmer.sh start --detach` to return after the readiness check and `./run-glimmer.sh logs` to follow the log later.

**Access is unauthenticated.** Anyone who can reach the port can use inference and the engine controls. Use a trusted network or start with `./run-glimmer.sh serve --host 127.0.0.1` for local access only. For another device use the PC's LAN IPv4 address printed at startup.

Configure the harness with base URL `http://127.0.0.1:8080/v1`, model ID `glimmer` and a placeholder key such as `local`. The server exposes Chat Completions, raw Completions and a stateless subset of Responses. Tools execute in the harness. The server can run **up to four independent text sessions** and queue five more by default. For reliable prefix reuse, send a distinct, stable `prompt_cache_key` per conversation. Agents using a common document can name a [prompt cache source](docs/serving.md#reuse-a-document-across-agents) to share its prefix. For Pi, see the [provider example](tools/pi-models.json) and [tested setup](docs/agents.md). Keep the system instructions and tool definitions stable across calls so the engine can reuse the document prefix.

Start directly at 1M with `./run-glimmer.sh --context 1M`. Use `./run-glimmer.sh context 1M` to grow the live server and `./run-glimmer.sh context 256K` to return. Set the same context limit in the harness. Choose `reasoning_effort` in the harness for Chat Completions or `reasoning.effort` for Responses. Leave `direct` disabled for functions.

Fast prefill keeps all global keys and uses mixed precision in eligible long text blocks. It can change answers. For reference precision send `"fast_prefill": false, "sparse_prefill": false`. Sparse prefill remains experimental. The [long-context API benchmarks](docs/agents.md) separate cold input, cached questions, tool results, decoding and retrieval quality. The [serving chart](docs/serving-4090.html) compares 1–4 clients and shows how long each stream waited. The [context chart](docs/context-4090.html) shows the earlier [reference-precision measurements](docs/context.md).

### What to expect on this RTX 4090

The [current measurements](docs/serving.md#measurements-on-this-pc) use a 350 W limit, the official INT4 model, fast prefill and automatic drafting. Each row starts with an empty prompt cache and a loaded model. Decode combines three code tasks with five sampled tasks. The final column measures time to visible text at the client after changing 32–42 tokens.

| Single-client prompt | Cold input tok/s | Mixed decode tok/s | Edited first text, median |
| ---: | ---: | ---: | ---: |
| 32,137 | 5,943 | 162.0 | 21.3 ms |
| 130,217 | 5,319 | 143.7 | 27.9 ms |
| 261,597 | 4,630 | 135.7 | 37.9 ms |
| 1,047,957 | 2,597 | 105.3 | 87.9 ms |

With four separate cached prompts near 261K each, the server produced **382 output tok/s combined** compared with **198 tok/s** serving them in series. With all four caches empty, the clients waited 133–229 seconds for first text. For your own workload, run `./run-glimmer.sh report --by-context` after a session.

## Start chatting

Open [Glimmer in your browser](http://127.0.0.1:8080/) on the server PC. Choose **Direct answer** beside the paperclip for short replies, or set a reasoning level for longer tasks. Attach an image, video, text document or source file with the paperclip. Dragging and pasting also work.

The text budget is 32 MiB of UTF-8 across the rendered prompt, including conversation history and text attachments. The token limit also applies. Check the count beside the prompt before sending a long file. The monitor shows progress while the GPU reads it. The chat collapses long pasted messages to a preview. **Show full message** expands the text. Copy, edit, export and model input always use the complete message.

Press Enter to send, Shift+Enter for a new line, Esc to stop a reply or Ctrl+K for a new chat. Editing an earlier prompt opens a separate conversation and preserves the original. Use the export icon to save the visible conversation as Markdown.

![Glimmer local chat](docs/chat.png)

Open the GPU panel and select **Engine → Context window** to switch the running server between 256K and 1M. A change affects all clients. A cached prefix that fits survives the switch. Reducing the limit below the live cache length clears that cache. The server keeps the new limit through an unload and returns to the startup limit on restart.

**Engine → Long text prefill** controls how this tab reads large documents. The initial selection inherits the server setting. **Full** uses reference attention, **Fast** enables mixed precision and **Sparse** experimentally skips some keys. The choice resets on reload.

The engine monitor also shows memory, temperature, throughput and token counts. You can unload the model there. The next message reloads the model. Chat history, attachments and generation settings stay in the browser profile for that origin. Use the same hostname and port to return to them.

```bash
./run-glimmer.sh status      # Check the server and GPU
./run-glimmer.sh logs        # Follow startup, requests, progress and timings
./run-glimmer.sh report      # Summarize the current or last server log
./run-glimmer.sh report --by-context  # Compare speed and delays as the prompt grows
./run-glimmer.sh context 1M  # Grow the running server to 1,048,576 positions
./run-glimmer.sh context 256K  # Return to 262,144 positions
./run-glimmer.sh load        # Preload the text model
./run-glimmer.sh clear       # Drop cached prompt and visual features
./run-glimmer.sh unload      # Free GPU memory and keep the page available
./run-glimmer.sh stop        # Stop the server
```

The script manages only the process it started in this directory. Each launch writes a fresh `build/server.log`. Use `--start-unloaded` to delay loading until the first request, `--idle-timeout 600` to release VRAM after ten idle minutes, `--no-fast-prefill` for reference precision or `--port 8081` for another port. Apply new startup options by stopping and starting the server.

Slots are created as clients arrive. Use `./run-glimmer.sh --parallel 2 --queue 3` to run up to two text sessions with three more requests waiting. Use `--parallel 1` for exclusive generation. Image and video requests run exclusively. At 1M, available VRAM can limit concurrency.

Up to five evicted named text prompts can stay in RAM. These backups are created on demand. Set `--ram-slots 0` to disable this. For repeated work on a large document, add `--ram-cache` to keep one alternate text prompt per slot across anonymous conversation switches. Use `--idle-cache` to preserve a prompt in system RAM when the idle timer releases the GPU. `--ram-cache` and `--idle-cache` default to off. A 1M snapshot can use about 5.8 GiB with edit checkpoints. A manual `unload`, `clear` or `stop` discards the snapshots. The engine never writes them to disk. See [cache behavior](docs/api.md#context-size).

## Terminal

Each direct terminal command loads a separate model. If the browser server has the model loaded, run `./run-glimmer.sh unload` first. Alternatively, use the HTTP API below to share its GPU allocation.

```bash
./run-glimmer.sh ask "What is 123 times 27?" --direct --temperature 0
./run-glimmer.sh chat --effort low
./run-glimmer.sh ask "Transcribe this sign." --image sign.png
./run-glimmer.sh ask "Describe the main events in order." --video clip.mp4 --max-frames 32
./run-glimmer.sh ask --file prompt.txt --system "Give a short code review."
./run-glimmer.sh ask --context 1M --file long-prompt.txt --direct
./run-glimmer.sh complete "The capital of France is" --temperature 0 -n 1
./run-glimmer.sh request -f request.json --json
./run-glimmer.sh --help
```

In terminal chat, use `/image FILE`, `/video FILE` or `/file FILE` to attach a local file to the next question. Other commands include `/stats`, `/direct`, `/effort low`, `/reset` and `/quit`. The terminal keeps history in memory. Use `--json` for a machine-readable answer with usage and timings, and `--quiet` to suppress diagnostics. Single prompts also work over stdin.

- **Output budget** — `-n` counts generated tokens, including internal reasoning and control tokens. The default is 4,096. If generation hits the limit before the visible answer, increase it or use `--direct`. Internal reasoning stays hidden in chat.
- **Sampling** — The defaults are temperature 1, top-p 0.95 and top-k 64. Use `--temperature 0` for greedy output. For repeatable sampling, pass `--seed 203` and a fixed `--date 2026-12-19`. The default `--sampler auto` uses inverse CDF with an explicit seed and Gumbel-max otherwise. Select `--sampler cdf` or `--sampler gumbel` to pin the method.
- **Speculative decoding** — `--draft auto` loads the matching assistant when available and memory permits. It adjusts the number of candidates, checks for copied prompt spans, repeated output patterns and tool markup, and pauses drafting when the saved work no longer covers verification. The target samples every committed token. Use `--draft off` to save VRAM or `--draft on` to request the assistant explicitly. In the terminal, `--draft-nodes 4`, `8`, `16` or `32` fixes the verification budget. Zero restores automatic selection.
- **Context and prefill** — `--context` accepts `256K`, `1M` or a token count up to 1,048,576. The engine reads up to 2,048 tokens per batch and reduces the size as attention grows. Set a smaller upper limit with `--batch`. DFlash needs at least 16.
- **Fast prefill** — Use `--fast-prefill` or `"fast_prefill": true` for long text. All global positions remain visible. The mixed-precision operations can affect the model's output. Use the [API guide](docs/api.md#long-text-prefill) to choose the precision for individual calls.
- **Experimental sparse prefill** — `--sparse-prefill` skips some older keys. It lost many more facts at 1M in the [retrieval checks](docs/agents.md#retrieval). Leave this off for an agent that needs to find specific files or identifiers.

## Connect a local client

Use base URL `http://127.0.0.1:8080/v1`, model `glimmer` and any nonempty placeholder if your client requires a key. For LAN clients replace `127.0.0.1` with the server's IPv4 address. The HTTP Host must match the destination address and port. Browser requests must come from the same origin.

```bash
curl --silent --show-error --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"direct":true,"max_tokens":64}'
```

The [API guide](docs/api.md) includes streaming, media, function calls, timings and an OpenAI Python client example. The [serving guide](docs/serving.md) covers concurrent clients, memory limits, cancellation and reproducible throughput tests. The server returns tool calls to the harness. It never runs tools or generated code.

## Models and build

The three pinned snapshots are in `~/Models/meta-models/`. The original [BF16 release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is retained for comparison. Its full weights occupy 55.46 GiB. The engine uses [Meta’s trained INT4 release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) and the optional [matching assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant). The vision shard loads only on a media request.

| Snapshot | Tensor size | Use |
| --- | ---: | --- |
| `Muse-Glimmer-1.5-30B-INT4` | 13.38 GiB text + 1.54 GiB vision | Required at runtime |
| `Muse-Glimmer-1.5-30B-INT4-assistant` | 1.63 GiB | Optional speculative decoding |
| `Muse-Glimmer-1.5-30B` | 55.46 GiB | Optional CPU reference |

Each live server slot starts with **156 MiB** of local KV. The global cache grows in 104 MiB increments on this GPU. A full slot needs **1,196 MiB at 256K** or **4,316 MiB at 1M** for target KV. It keeps the local layers in BF16 and the global layers in 4-bit groups of 32 with FP16 metadata. Allow additional room for CUDA, workspaces, other GPU users and the optional assistant’s feature and attention buffers. Live changes normally keep the same GPU addresses and preserve fitting prefixes. `--no-paged-kv` uses fixed allocations and needs replacement space during a resize.

Long prefill can borrow up to **2,240 MiB at 256K** or **2,624 MiB at 1M** to reuse unpacked KV across groups of queries. It chooses a smaller workspace or reads the packed cache directly when VRAM is tight. This temporary allocation is released when prompt processing finishes.

To speed up edits in long documents, the engine saves earlier sliding windows in system RAM when space permits. These checkpoints use up to 1,248 MiB per prefix. An extended reply can require up to 416 MiB more per slot to protect the end of the prompt. That copy can use system RAM when VRAM is low. Clearing the cache or unloading the model releases them. Start with `./run-glimmer.sh start --no-checkpoints` to disable them. Normal GPU prefix reuse stays enabled.

The build targets **Linux x86-64 and CUDA SM 8.9**. This machine uses CUDA 13.5. Build dependencies include CMake 3.24+, Ninja, a compatible C++20 host compiler, the CUDA toolkit, NVML, pkg-config, PCRE2, llhttp and the FFmpeg development libraries `libavcodec`, `libavformat`, `libavutil` and `libswscale`. The optional libedit package adds line editing. The browser assets are compiled into the executable. Inference runs without Python, PyTorch or internet access.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8
ctest --test-dir build --output-on-failure
```

The launcher builds the main executable as needed. To restore or verify model files on another installation, run `./download.sh int4` and optionally `./download.sh assistant` or `./download.sh bf16`. These commands need Bash, curl, flock, sha256sum and Python 3. Set `MODEL_ROOT` to change the download root. Use `GLIMMER_MODEL` or `--model` to point the executable at the INT4 snapshot directory, and `--draft-model` to override the assistant location. The downloader checks all files against the [pinned manifests](reference/). It preserves an existing file with a conflicting checksum and stops with its path.

## Scope and verification

- This build serves one Glimmer checkpoint family on SM 8.9. It accepts text, images and sampled video frames and generates text. Audio and remote media downloads are unsupported.
- [Validation and benchmarks](docs/validation.md) describe the checks on this PC, including prompt replay, draft agreement, long retrieval and numerical differences from the CPU references.
- [Model research](RESEARCH.md) covers architecture, memory, quantization and the decision to use CUDA. [Included material](third_party/NOTICE.md) lists bundled sources and licenses.
