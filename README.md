# Glimmer

Native C++20/CUDA inference engine and local OpenAI-compatible server for **Muse Glimmer 1.5 30B** (text, image, and video) on a single **NVIDIA RTX 4090** (SM 8.9). Reads Meta's packed INT4 safetensors or uniform Meta INT4 QAT GGUF files (including [`nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF`](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF)) directly with zero Python or PyTorch runtime dependencies, and ships with a built-in browser chat UI and interactive terminal CLI.

## Highlights

- **256K → 1M Live Context**: Paged CUDA virtual-memory KV cache (BF16 local sliding windows + 4-bit global layers). Resize live between `256K` (262,144) and `1M` (1,048,576) tokens without restarting.
- **Fast Prefill & Lossless Speculative Decode**: Mixed-precision INT8/FP8 long-context prefill, adaptive **DFlash-2** speculative tree verification (up to 32 nodes), prompt-span lookup, and up to 4 concurrent continuously batched sequences.
- **OpenAI-Compatible HTTP/1.1 Server**: Exposes `/v1/chat/completions`, `/v1/completions`, and stateless `/v1/responses` with persistent Keep-Alive, CORS (`OPTIONS` preflight), SSE streaming, multimodal attachments, and function calling (`auto`, `none`, `required`, or named tool).
- **Single Self-Contained Executable**: Compiled-in web UI (`http://127.0.0.1:8080/`) with live GPU telemetry plus a standalone CLI (`ask`, `chat`, `complete`, `request`).

![Glimmer local chat](docs/chat.png)

---

## Performance (RTX 4090, 350 W)

All measurements use a single GeForce RTX 4090 (24 GiB VRAM, 350 W cap), Meta's official INT4 checkpoint, and the optional DFlash-2 assistant.

### Short & Streaming Replies

| Workload | Mode | Throughput | Notes |
| :--- | :--- | ---: | :--- |
| Greedy Python (`181` tok) | `draft=auto` | **507.6 tok/s** | 387 ms total vs. 2,749 ms (`66.2 tok/s`) with `draft=off` |
| Sampled prose (`155` tok, T=0.7) | `draft=auto` | **173.4 tok/s** | 920 ms total vs. 2,360 ms (`66.1 tok/s`) with `draft=off` |
| 32K cached SSE stream (`129` tok) | `draft=auto` | **403.7 tok/s** | ~1.1 ms client TTFT (0.2–0.3 ms engine TTFT) |
| Verified prompt-lookup edits | `draft=auto` | **1,654 – 3,520 tok/s** | Exact target verification on copied/edited code & JSON |

### Long-Context Scaling (Fast Prefill + Auto Draft)

Each row starts from an empty prompt cache with the model loaded. Mixed decode aggregates 3 greedy code tasks and 5 sampled tasks; edited first text measures client TTFT after modifying 32–42 tokens.

| Prompt Tokens | Cold Prefill | Mixed Decode | Edited TTFT (median) |
| ---: | ---: | ---: | ---: |
| 32,137 | 5,943 tok/s | 162.0 tok/s | 21.3 ms |
| 130,217 | 5,319 tok/s | 143.7 tok/s | 27.9 ms |
| 261,597 | 4,630 tok/s | 135.7 tok/s | 37.9 ms |
| 1,047,957 | 2,597 tok/s | 105.3 tok/s | 87.9 ms |

- **Concurrent serving**: With four separate cached prompts near 261K tokens each, the server reaches **382 tok/s combined** vs. **198 tok/s** in series (133–229 s cold TTFT when all four caches start empty).
- Inspect your own sessions anytime with `./run-glimmer.sh report --by-context`.

---

## Quick Start

### 1. System & Build Requirements

- **Platform**: Linux x86-64 with an NVIDIA SM 8.9 GPU (RTX 4090, 24 GiB VRAM).
- **Toolchain**: CUDA Toolkit (tested with CUDA 13.5) + NVML, CMake 3.24+, Ninja, and a C++20 compiler.
- **Libraries**: `pkg-config`, `libpcre2-8`, `libllhttp`, FFmpeg dev libraries (`libavcodec`, `libavformat`, `libavutil`, `libswscale`), and optional `libedit` for CLI line editing.
- **Inference runtime**: No Python, PyTorch, or internet access required.

### 2. Download Models

Run `./download.sh` (requires Bash, `curl`, `flock`, `sha256sum`, and Python 3). Files are verified against the [pinned SHA-256 manifests](reference/) and saved under `~/Models/` by default (override with `MODEL_ROOT`).

```bash
# Option A: Official Meta INT4 safetensors + DFlash-2 assistant
./download.sh int4
./download.sh assistant

# Option B: Unbound Meta INT4 QAT GGUF suite (text INT4-Q4_K + INT4 mmproj + INT4 DFlash-2)
./download.sh gguf
```

| Snapshot / File | Size | Role |
| :--- | ---: | :--- |
| [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) | 13.38 GiB text + 1.54 GiB vision | Official INT4 safetensors (vision loads on demand) |
| [Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) | 1.63 GiB | Official DFlash-2 safetensors assistant |
| [Muse-Glimmer-1.5-30B-Unbound-GGUF](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF) (`INT4-Q4_K` + `mmproj` + `dflash`) | 14.61 + 1.55 + 1.75 GiB | Meta INT4 QAT uniform `Q4_K` GGUF suite (unpacked on load to native 13.38 GiB VRAM layout; also `gguf-text`, `gguf-vision`, `gguf-assistant`) |
| [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 55.46 GiB | Optional BF16 CPU reference (`./download.sh bf16`) |

To load from a custom location, set `GLIMMER_MODEL` or pass `-m`/`--model <dir-or-.gguf>`, `--mmproj <file.gguf>`, and `--draft-model <dir-or-.gguf>`.

### 3. Build & Run

`./run-glimmer.sh` automatically configures and builds `build/glimmer` in Release mode, loads the INT4 model, and starts the server in the foreground on `0.0.0.0:8080` with fast prefill and automatic drafting enabled:

```bash
./run-glimmer.sh          # Default safetensors (or GGUF if only GGUF is installed)
./run-glimmer.sh --gguf   # Serve nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF (INT4-Q4_K)
```

Or build and run the C++ test suite explicitly:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8
ctest --test-dir build --output-on-failure
```

> [!IMPORTANT]
> The server listens on **`0.0.0.0:8080` without authentication** by default. Anyone who can reach the port can run inference and invoke engine controls. Use a trusted network or bind to loopback only with `./run-glimmer.sh --host 127.0.0.1`.

---

## Server Lifecycle & Flags

`run-glimmer.sh` manages only the server process started from this directory and writes logs to `build/server.log`.

```bash
./run-glimmer.sh start                  # Start in background and follow logs (Ctrl+C detaches)
./run-glimmer.sh start --detach         # Start in background and return once ready
./run-glimmer.sh logs                   # Follow live server logs
./run-glimmer.sh status                 # Show server state and GPU memory
./run-glimmer.sh report                 # Summarize the current or most recent session log
./run-glimmer.sh report --by-context    # Group throughput and TTFT by prompt length
./run-glimmer.sh context 1M             # Resize running server live to 1,048,576 tokens
./run-glimmer.sh context 256K           # Resize running server live to 262,144 tokens
./run-glimmer.sh load                   # Preload text weights into VRAM
./run-glimmer.sh clear                  # Drop cached KV prefixes and visual features
./run-glimmer.sh unload                 # Release GPU memory while keeping the server up
./run-glimmer.sh stop                   # Stop the server
```

### Common Startup Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host <ip>` / `--port <n>` | `0.0.0.0` / `8080` | Bind address and TCP port |
| `--gguf` / `-m`, `--model <path>` | auto | Select Unbound INT4 QAT GGUF suite, custom `.gguf` file, or checkpoint directory |
| `--mmproj <file>` / `--draft-model <path>` | auto | Override vision `mmproj` `.gguf` or DFlash-2 assistant `.gguf` / directory |
| `--context <size>` | `256K` | Context window (`256K`, `1M`, or exact token count up to `1048576`) |
| `--parallel <1..4>` / `--queue <0..64>` | `4` / `5` | Max concurrent active text sessions and waiting queue depth |
| `--no-fast-prefill` | off | Default to exact reference BF16 prefill attention |
| `--start-unloaded` | off | Delay GPU weight loading until the first request |
| `--idle-timeout <sec>` | `0` (off) | Automatically release GPU VRAM after N idle seconds |
| `--ram-slots <0..8>` | `5` | Evicted named prompts parked in host RAM (on demand, never written to disk) |
| `--ram-cache` / `--idle-cache` | off | Keep one alternate anonymous prompt per slot / preserve prompt across idle unload |
| `--no-checkpoints` | off | Disable host-RAM sliding-window edit checkpoints |
| `--no-paged-kv` | off | Use fixed per-slot VRAM allocations instead of CUDA virtual-memory pages |

*Startup options take effect on the next `start` / `serve` launch. Manual `unload`, `clear`, or `stop` discards in-memory RAM snapshots.*

---

## HTTP API & Coding Agents

Configure any OpenAI-compatible client or coding harness with:

- **Base URL**: `http://127.0.0.1:8080/v1` (or your LAN IPv4/hostname)
- **Model ID**: `glimmer`
- **API Key**: any non-empty placeholder (e.g. `local`)

```bash
curl --silent --show-error --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glimmer",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "temperature": 0,
    "direct": true,
    "max_tokens": 64
  }'
```

### Agent Best Practices

- **Endpoints**: Supports `/v1/chat/completions`, `/v1/completions`, and a stateless `/v1/responses` subset over persistent HTTP/1.1 Keep-Alive with full CORS support. Tools execute in the client harness—the server never runs tools or generated code.
- **Prefix reuse**: Send a stable `prompt_cache_key` (or `X-Glimmer-Session` header) per conversation and keep system instructions and tool definitions unchanged across turns. Multiple agents sharing a repository can set `prompt_cache_source` to [fork a live GPU prefix](docs/serving.md#reuse-a-document-across-agents).
- **Reasoning & tools**: Set `reasoning_effort` (Chat Completions) or `reasoning.effort` (Responses). Keep `direct` disabled when using function tools.
- **Precision control**: Fast prefill keeps all global keys using mixed precision for long text blocks. Send `"fast_prefill": false, "sparse_prefill": false` for reference BF16 attention. Avoid `--sparse-prefill` for agents requiring exact needle-in-a-haystack retrieval (see [retrieval benchmarks](docs/agents.md#retrieval)).
- **Pi setup**: See [tools/pi-models.json](tools/pi-models.json) and the [agent guide](docs/agents.md).

---

## Browser UI & Terminal CLI

### Browser UI

Open **`http://127.0.0.1:8080/`** after starting the server:

- **Controls**: Toggle **Direct answer** for concise replies or choose a reasoning effort level. Press `Enter` to send, `Shift+Enter` for a newline, `Esc` to stop generation, or `Ctrl+K` for a new chat.
- **Attachments**: Click the paperclip, drag-and-drop, or paste images, videos, and text/source files (up to **32 MiB** of UTF-8 text per rendered prompt; long pastes collapse to a preview while preserving full input for copy/edit/export).
- **History & Export**: Editing an earlier turn forks a new branch without overwriting the original; export visible chats to Markdown. History lives in your browser profile for that origin.
- **Engine Monitor**: View live VRAM, temperature, throughput, and token counts; switch **Context window** (`256K` / `1M`), select **Long text prefill** (`Full` / `Fast` / `Sparse`), or unload the model from GPU.

### Terminal CLI

Direct CLI invocations load an independent model instance—run `./run-glimmer.sh unload` first if the background server already holds GPU VRAM.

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

- **Interactive chat commands**: `/image FILE`, `/video FILE`, `/file FILE`, `/stats`, `/direct`, `/effort <level>`, `/reset`, `/quit`.
- **Key generation flags**:
  - `-n <tokens>`: Output budget including hidden reasoning tokens (default `4096`). Use `--direct` for short answers without reasoning.
  - `--temperature <f>`, `--seed <n>`, `--date <YYYY-MM-DD>`, `--sampler <auto|cdf|gumbel>`: Defaults to `T=1`, `top_p=0.95`, `top_k=64` (`auto` uses inverse CDF when seeded, Gumbel-max otherwise).
  - `--draft <auto|on|off>` and `--draft-nodes <0|4|8|16|32>`: Control DFlash-2 speculative drafting (`0` = adaptive).
  - `--batch <16..2048>`, `--fast-prefill`, `--sparse-prefill`, `--json`, `--quiet`: Control prompt chunking, prefill precision, and output format (single prompts also read from `stdin`).

---

## Memory Footprint (RTX 4090)

| Component | Location | Size | Notes |
| :--- | :--- | ---: | :--- |
| INT4 text model | GPU VRAM | 13.38 GiB | Resident while loaded |
| Vision tower + projector | GPU VRAM | 1.54 GiB | Loaded on demand for image/video |
| DFlash-2 assistant (optional) | GPU VRAM | 1.63 GiB | Plus feature/attention scratch |
| Target KV cache (per slot) | GPU VRAM | 156 MiB base | Grows in 104 MiB pages: **1,196 MiB @ 256K**, **4,316 MiB @ 1M** |
| Long-prefill staging scratch | GPU VRAM | Up to 2,240–2,624 MiB | Temporary (256K / 1M); released after prefill, shrinks if tight |
| Sliding-window edit checkpoints | Host RAM | Up to 1,248 MiB / prefix | Plus up to 416 MiB prompt-end backup on long replies |
| Parked 1M session snapshot | Host RAM | ~5.8 GiB | On-demand via `--ram-slots` / `--ram-cache` / `--idle-cache` |

---

## Documentation & Scope

This engine targets the **Muse Glimmer 1.5 30B** checkpoint family on **Linux x86-64 / CUDA SM 8.9** with text, image, and sampled video frame inputs (audio and remote media URL downloads are unsupported).

- [API Reference](docs/api.md) — Streaming, multimodal payloads, function calling, Responses API, timings, and OpenAI SDK usage
- [Concurrent Serving Guide](docs/serving.md) ([Interactive Chart](docs/serving-4090.html)) — Multi-client batching, VRAM scheduling, prefix forking, and throughput sweeps
- [Coding Agents & Retrieval](docs/agents.md) — Pi harness integration, tool latency, and 256K–1M retrieval accuracy
- [Long-Context Benchmarks](docs/context.md) ([Interactive Chart](docs/context-4090.html)) — Reference-precision 512 → 1M token scaling and TTFT
- [Validation & Verification](docs/validation.md) — Test matrix, numerical parity against CPU/Transformers references, and vision speed
- [Architecture & Research Notes](RESEARCH.md) — Model layout, INT4 quantization, and CUDA design decisions
- [Third-Party Notices](third_party/NOTICE.md) — Bundled libraries and licenses
