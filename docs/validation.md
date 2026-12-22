# Validation on one RTX 4090

The engine was built and exercised on Linux with a Ryzen 9 7950X3D, 124 GiB of usable host RAM and a GeForce RTX 4090 with 24,564 MiB of VRAM. The build used CUDA 13.5.79, GCC 16.2.1 and CMake 4.5.2. Results here describe this machine and these fixtures. They are not estimates for other GPUs or general quality scores.

The GPU ran at its existing **350 W power limit**. During the million-token retrieval test, one sample from `nvidia-smi` showed 349.5 W, 100% GPU utilization and 22,170 MiB in use on the whole card. That snapshot includes other desktop allocations. The timings below use the existing clock and power settings.

## Reproduce

Run these commands from the project directory. Avoid loading a second copy of the model while running GPU tests. If the background launcher has the weights resident, first run `./run-glimmer.sh unload`. Test servers use temporary loopback ports and exit when their tests finish.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8
ctest --test-dir build --output-on-failure

python3 -B tests/cli.py
python3 -B tests/conversations.py
python3 -B tests/api.py
python3 -B tests/launcher.py
python3 -B tests/lifecycle.py
python3 -B tests/media.py --full-size --context 1M
python3 -B tests/media_pressure.py
python3 -B tests/browser.py
python3 -B tests/sdk.py

build/glimmer-draft
python3 -B tests/speculative.py
python3 -B tests/fast_cache.py
python3 -B tests/tool_draft.py
python3 -B tests/repetition.py --include-off
python3 -B tests/parallel.py
python3 -B tests/serving_reports.py
python3 -B tests/serving_chart.py
python3 -B tests/queue_burst.py
python3 -B tests/queue_burst.py --ram-slots 2
python3 -B tests/session_soak.py --cycles 16
python3 -B tests/session_soak.py --cycles 16 --separate-question
python3 -B tests/fork.py
python3 -B tests/live_fork.py
python3 -B tests/responses.py
python3 -B tests/stream_idle.py
python3 -B tests/ram_cache.py
python3 -B tests/benchmark.py --rounds 5 --json
python3 -B tests/lookup.py --rounds 3 --long
python3 -B tests/long_context.py --tokens 65300 --context 64K --switch --boundary --grow --idle
python3 -B tests/long_context.py --tokens 261990 --grow --boundary
```

- The compiled tests use the local snapshots. `ctest --test-dir build -LE GPU` runs the host-only checks.
- The launcher test uses a temporary copy of the executable, an unloaded model and a separate loopback port. It checks log following, readiness, context switching and a port conflict. It also checks the offline report against two log formats and rejects status comparisons across restarts or while busy. Benchmark fixtures explicitly select reference prefill unless fast prefill is requested.
- The CLI, conversation, API, lifecycle, speculative decoding, benchmark and retrieval scripts need Python 3.11+ with its standard library. The CLI test includes a deliberately incomplete optional assistant to test recovery. The draft-specific tests need the assistant installed.
- The media script also uses ImageMagick 7, DejaVu Sans Bold and FFmpeg with libx264. The browser script needs Chromium, ChromeDriver and the same image fixture dependencies. The chart check uses these browser tools on the saved HTML file without loading the model. It uses a fresh temporary browser profile and saves screenshots to `/tmp/glimmer-ui-check/`. To test just metadata and controls without loading the model, pass `--metadata` to the media script and `--ui-only` to the browser script.
- The SDK test uses the OpenAI Python client with a dummy key and a local endpoint. It uses the client’s own HTTP dependency with environment proxies disabled. No client package is needed for the C++ executable.
- The near-limit test below is optional. It uses most of the GPU for an extended period and sends one large synthetic prompt. The context capacity includes the completion, so the test leaves a small output allowance.

```bash
python3 -B tests/long_context.py --tokens 1048430 --context 1M --boundary --idle
```

## Concurrent serving

The [serving guide](serving.md) includes current comparisons, raw data and reproduction commands. The [verification log](benchmarks/serving/verification.json) records the executable hash, test groups, Pi client timings and boundary checks for this build. The following checks address correctness independently of throughput.

- [Batched inference](../tests/batching.cpp) compares every output score with solo inference. It covers verification trees with different lengths, assistant candidates and transitions, and interleaving prompt work with verification at both precisions. Two cases run a 32-row tree or a 2,048-token tool result on a separate stream during a document read and compare the scores of both clients with solo runs.
- [Parallel HTTP](../tests/parallel.py) compares four independent requests with target-only decoding. It tests overload, cancellation while waiting for a slot or VRAM, control barriers, live context changes, different cache keys, RAM recovery after long replies, early edits and the fixed-allocation fallback.
- [Queue capacity](../tests/queue_burst.py) checks that the server reaches four active and five waiting during a burst of nine independent clients. Two more bursts compare the replies and verify the aggregate token counters with the default five parked prompts and with two. The [benchmark recovery test](../tests/serving_reports.py) uses temporary files to check interrupted runs, locking and detection of modified results.
- [Page ownership](../tests/pages.cpp) shares a prefix between three address ranges. It checks the bytes in every KV column after edits, including a token that crosses a mapping boundary, and releases the source before the last reader. [HTTP branches](../tests/fork.py) test user separation, prefix matching, precision changes, slot takeover and parent eviction. [Shared ledgers](../tests/shared_prompt.py) compare all four streams with separately evaluated answers.
- [Active branches](../tests/live_fork.py) send a second question during prefill and another during decode. These checks cover disconnected readers, a cancelled source, different users, an edit and a solo replay. The [four-client arrival test](../tests/branch_arrival.py) compares complete streamed replies with independent inference.
- [Concurrent coding sessions](../tests/coding_clients.py) replay six file reads and answers for each client. Repositories are generated in memory before timing. Each client checks the tool path, answer format and prefix reuse. The [report](../tools/serving_results.py) checks every tool, answer hash and token count against a serial replay, including the first client against the independent single-user workload. No generated code is executed.
- [Vision under memory pressure](../tests/media_pressure.py) targets the 24 GiB RTX 4090. It requests two large text budgets after OCR, disconnects the long stream early and checks reuse of the first image and recognition of a new image.
- [Serving benchmarks](../tools/serving_results.py) check paired outputs, including answers for the long ledgers, tool names and arguments, response hashes, token counts and finish reasons where recorded. All benchmarks use local synthetic inputs.

### Switching APIs under sustained load

The [session stress test](../tests/session_soak.py) runs on a temporary server with the normal launch defaults. Eight clients alternate streaming Chat Completions and Responses while changing the ends of 12K–64K documents. Two users share the same four key names. The test first obtains 24 reference replies with drafting disabled. A ninth client disconnects after the first visible text once per round. After every round the test reconciles per-request usage with the server totals and checks that no output reservations or pending GPU steps remain.

In the [16-round run](benchmarks/serving/soak.jsonl), all **1,024** response texts, finish reasons and token counts matched the references. Each API handled 512 of those replies. The run generated 57,344 tokens and reused 29,937,237 of 31,991,312 input tokens (93.58%). The server recorded all 16 interrupted streams, 711 evictions and 707 RAM restores. No request was rejected by the admission queue. Clearing the cache at the end released all reported saved positions, host checkpoints, parked prompts, shared pages and output reservations. The engine keeps its fixed local rings while loaded.

An earlier attempt ended on a termination signal in its second round. The cause was undetermined. Only the fresh uninterrupted run contributes to these results.

The [second layout](benchmarks/serving/soak-separate.jsonl) used the same text in two user messages so that editing a question kept the preceding document unchanged. This run also matched all 1,024 references, with 16 intentional interruptions and 649 restores. The [comparison](serving.md#editing-a-question-under-load) includes queueing, first text, cache reuse and busy time. A standalone document message changes the template and the token sequence, so each layout has separate baselines.

## Complete replies

The [short benchmark](../tests/benchmark.py) uses two direct-answer chats. Each task has one warm-up per mode and five measured runs. The GPU holds the weights throughout and each request clears the prefix. Every run produced the same complete reply for its task. The code check parses the result and looks for a Python function named `lower_bound`. The prose check looks for an explanation of shadows with at least 46 words.

| Task | Draft | Output tokens | Decode tokens/s | Engine time |
| --- | --- | ---: | ---: | ---: |
| Python binary search, greedy | Auto | 181 | 504.9 | 389 ms |
| Python binary search, greedy | Off | 181 | 66.2 | 2,750 ms |
| Explanation, temperature 0.7 | Auto | 155 | 172.8 | 924 ms |
| Explanation, temperature 0.7 | Off | 155 | 66.2 | 2,360 ms |

The timer counts tokens after the first sample. The engine time includes prompt processing and generation. The [context report](context.md) has measurements of streaming delay, mixed workloads and how decode rates change as the prompt grows.

### Verified copies and edits

The [edit benchmark](../tests/lookup.py) uses greedy decoding. Each task starts with an empty prefix cache. It takes the median of three warmed accelerated runs and one sequential control. Each result had the same text and finish reason across all modes. The two JSON checks also parse and compare every record against the intended data. The first changes one interval among 80 objects. The second replaces all 29 occurrences of a region name with a longer name.

| Task | Output tokens | From lookup blocks | Draft off | DFlash-2 only | Auto with lookup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Copy Python | 371 | 352 | 66.0 | 752.4 | 2,621.6 |
| Add a docstring | 388 | 336 | 66.0 | 700.4 | 1,654.4 |
| Replace a country | 373 | 335 | 66.1 | 755.9 | 1,839.4 |
| Change one JSON field | 2,163 | 2,119 | 65.2 | — | 3,519.9 |
| Rename a region | 815 | 762 | 65.8 | — | 2,527.0 |

The final three columns are decode tokens/s. The dash means the intermediate mode was skipped. These high rates require long spans that already appear in the prompt. The target checks each copied or modified token. The lookup count includes tokens sampled by those verification calls.

## Long-context behavior

The [agent server checks](agents.md#measurements-on-this-pc) include an isolated Pi client, HTTP tool replies, client latency on warm prefixes, paired draft and ordinary continuations, and strict versus numeric retrieval. The fast path retains the trained global KV representation. It changes temporary attention precision during some text prefill blocks. The same prompt may have different continuations in reference and fast mode. Matching hashes apply to the two drafting settings **within** a given prefill mode.

The server and terminal default to **262,144** total tokens. The [browser controls](monitor.png) and the launcher let you switch to **1,048,576** while the server is running. The prompt, attachments, reasoning and completion share that budget.

The [boundary test](../tests/long_context.py) looks up `marigold` at the start of a repeated maintenance log. It verifies that the first request has no cache hits, checks replay and follow-up questions, and fills the last position with a single output token. It also checks that a completely full prompt is rejected. The 64K run switches between full and sparse attention. Growing the window must preserve compatible positions. The idle-cache case releases the weights and GPU cache, then restores a prompt from RAM. The [retrieval checks](context.md#experimental-sparse-prefill) use varied records, distractors and questions at several positions.

All three runs found the word. They use reference precision with every global key. The [timings](benchmarks/serving/verification.json) measure time to first visible text on the server, including queueing, tokenization and any model reload. Client serialization and HTTP transfer are excluded. The [fast-prefill measurements](serving.md#measurements-on-this-pc) use different documents and include retrieval questions with distractors.

| Starting window | Fresh input | Fresh | Repeat | Changed question | Last position tested |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64K | 65,300 | 12.89 s | 833.95 ms | 18.40 ms | 65,535 input + 1 output |
| 256K | 261,980 | 94.00 s | 1.49 ms | 22.19 ms | 262,143 input + 1 output |
| 1M | 1,048,425 | 842.26 s | 1,072.48 ms | 35.21 ms | 1,048,575 input + 1 output |

The 256K run kept the GPU resident, grew to 1M in 1.7 ms and returned to 256K for the boundary check. At 64K and 1M the repeat included reloading the model and restoring a 1,222.1 or 5,828.2 MiB RAM snapshot respectively. The changed question reused all except the last ten input tokens. All three runs rejected an input that filled the entire window. For the previous release see the [256K](benchmarks/retrieval-256K.txt) and [1M](benchmarks/retrieval-1M.txt) logs. A single repeated-log lookup does not predict accuracy on other documents.

## Loading weights

A development comparison copied all **17,770,284,544 bytes** of the five INT4 tensor payloads (text, assistant and vision) from the GPU back to the host. They matched independent file reads. The [upload test log](benchmarks/upload-check.txt) also records byte comparisons on the first 31 MiB plus 135 bytes of each shard with interrupted and partial reads injected and the pinned allocation unavailable. A read extending past the end of a file raised an error.

With the OS file cache warm, the previous loader mapped each shard and copied into three pinned buffers. The new loader reads file data directly into those buffers with `pread`. The [reload measurements](benchmarks) alternate two sets of six requests per loader on otherwise matching builds. Median target load time dropped from 881.2 to 842.3 ms and time to first text from 911.9 to 872.9 ms. The [streaming comparison](context.md#time-to-first-visible-text) uses a separate run and compares the complete engines, including the other changes.

## Correctness checks

**Repository contents.** All 49 files across three pinned snapshots matched their SHA-256 manifests. Total download size was 77,381,093,070 bytes. The native loader checks file ranges, expected index placement, tensor counts through complete name matching, shapes, dtypes and architecture settings. The [model audit](../RESEARCH.md) lists revisions and packing details.

**Clean build.** Reconfiguring in an empty build directory, building every normal target and the four optional benchmarks, and installing to a temporary directory succeeded. The fresh executable’s CUDA instructions matched the incremental build. The four host tests also passed under AddressSanitizer and UndefinedBehaviorSanitizer. The short kernel workload passed NVIDIA Compute Sanitizer’s memcheck, synccheck and racecheck tools. A separate memcheck of the shared KV page test also reported zero errors.

**End-to-end checks.** All ten CTest targets passed. The interactive terminal answered a question, reported cache statistics and cleared its history. A multi-turn session recalled information across more than 5,600 tokens. The HTTP tests covered streaming, stops spanning multiple tokens, tool calls and results, concurrent callers, disconnects, idle release and automatic reload. OpenAI Python 3.74.1 connected with a placeholder key and exercised model discovery, chat, streaming, usage, function calls and the legacy text completion endpoint. The SDK issued a deprecation warning for that last endpoint.

**Browser.** [Chromium tests](../tests/browser.py) opened a fresh profile, submitted a Python request, saved the reply, reloaded the page and branched from the first prompt. They switched the live context and prefill modes, checked the token budget for a 5 MiB document, and tested math, code highlighting, table rendering, cancellation, history deletion and the GPU unload button. The attachment tests read a sign from a PNG, found the word `LAVENDER` inside an uploaded text note and returned the color sequence of an MP4. Screenshots show the [desktop reply](chat.png), [narrow layout in dark mode](mobile.png) and [image transcription](image.png).

**Media.** Glimmer transcribed two different 896 × 336 labels individually and together. Repeating the same image reused all 384 visual features. Swapping in a same-size image discarded the old features and changed the answer from `RIVER 491` to `CLOUD 852`. A 1,792 × 1,792 input used the full 4,096 visual tokens and returned `GREEN 713`. For a four-second MP4 with a red segment followed by a blue segment, Glimmer answered `red, blue`. These are functional checks on synthetic inputs. The full-size test used the 1M window.

**Tokenizer and template.** The tokenizer matched the Hugging Face implementation in 1,021 cases, including long multilingual text, Unicode and special tokens. Eleven chat templates were byte-identical to the checkpoint’s Jinja output. They cover four reasoning levels, system and developer instructions, escaped special tokens, tools, a namespace, a tool result, JSON schema and media markers.

**Projections and attention.** The [kernel tests](../tests/kernels.cpp) compare packed matrix products with independent CPU calculations. They cover fractional offsets, zero vectors, common prompt lengths and partial tiles. The attention checks compare individual rows to branches and follow-up batches, including across changes in split count. Staged and direct paths must give identical BF16 output. Sparse selection has a separate CPU ranking and gather reference with ties and an incremental update. The [sparse replay test](../tests/sparse.cpp) exercises edits, mode changes, resizing and idle snapshots, and compares all 202,048 logits to fresh runs.

**Determinism.** A prompt processed as a single chunk and replayed from shorter prefixes produced identical scores across all 202,048 vocabulary entries. The [cache test](../tests/gpu.cpp) also checks replay across two local ring wraps. The draft tests compare greedy tokens directly and check both visible replies and token counts in seeded conversations. A draft is accepted only when its ID equals the next sample from the full model. Mismatches discard later scores. The assistant can therefore change how much work the GPU does without replacing the target distribution.

The [greedy token test](../tests/draft.cpp) matched 390 of 390 target predictions. The [conversation comparison](../tests/speculative.py) matched five complete replies with drafting enabled and disabled. They covered merge sort, an explanation, a story with frequency and presence penalties, a counting task and a summary beyond the local attention window. Each mode generated 3,095 tokens in total. Additional checks compare tree widths and both the inverse-CDF and shared Gumbel samplers. Each pair had identical answer text, finish reason, output count and reasoning count.

## Vision speed

The [encoder test](../tools/bench_vision.cpp) passes synthetic pixels to the GPU vision tower and projector. A video case uses one pair of frames. Each result is the median of five synchronized encodes after a warm-up. This measures visual inference, excluding file decoding, target prefill and text generation.

| Pixels | Input | Visual tokens | Previous (ms) | Current (ms) | Speedup |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 28 × 28 | image | 1 | 16.2 | 13.5 | 1.21× |
| 504 × 112 | image | 72 | 23.9 | 19.2 | 1.25× |
| 504 × 112 | video | 18 | 23.8 | 19.2 | 1.24× |
| 896 × 896 | image | 1,024 | 270.3 | 150.8 | 1.79× |
| 896 × 896 | video | 256 | 266.8 | 148.0 | 1.80× |
| 1792 × 1792 | image | 4,096 | 1,295.1 | 779.2 | 1.66× |
| 1792 × 1792 | video | 1,024 | 1,286.3 | 774.9 | 1.66× |

The [previous](benchmarks/vision-baseline.csv) and [current](benchmarks/vision.csv) CUDA paths returned identical feature bytes on all 28 cases. The 128,234,496-byte combined feature dump had SHA-256 `33fc8060c5c71f65296e570c2263174944c3a04c47fb5877bd504bb329e9e539`. The independent CPU comparison below shows a separate, pre-existing numerical difference.

## Independent numerical comparisons

These checks require additional local Python packages. The comparison environment used PyTorch 2.16.0+cpu, Transformers 5.27.1, tokenizers 0.23.3, safetensors 0.8.0 and Jinja2 3.1.6. The BF16 comparison uses the original snapshot and roughly 56 GiB of host RAM plus scratch. Omit `--bf16` to compare only against the packed reference.

```bash
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
python3 -B tests/tokenizer_reference.py
python3 -B tests/chat_reference.py
python3 -B tests/text_reference.py --bf16
python3 -B tests/vision_reference.py --sensitivity
```

The [text comparison](../tests/text_reference.py) uses the same known prefix at each of 110 positions of a small [Python binary search sample](../research/compare.py). It measures top-token agreement and mean KL divergence in nats against two separate reference paths. The packed reference runs the projection arithmetic on the GPU and the rest of Transformers on the CPU. The original BF16 model runs on the CPU.

| Reference compared to native INT4 CUDA | Top token matches | Mean KL | Maximum KL |
| --- | ---: | ---: | ---: |
| Packed INT4 with Transformers | 109 / 110 | 0.006677 | 0.124854 |
| Original BF16 with Transformers | 109 / 110 | 0.011461 | 0.206224 |

Native cross-entropy on this sample was 0.60115 nats per token. These measurements use teacher forcing. A single different token can change subsequent free-form generation.

The [vision comparison](../tests/vision_reference.py) uses a 504 × 112 asymmetric input that crosses a 32-patch window boundary. It compares native CUDA results to a CPU implementation of the Glimmer 1.5 layout. The test includes temporal patch order, row-major image positions, window masking, pooling and projection. Every independently checked block reached a minimum cosine of at least 0.999977 when fed matching inputs.

| Vision comparison | Mean cosine | Lowest token cosine |
| --- | ---: | ---: |
| Image pooling and projection on identical hidden states | 0.9999993 | 0.9999970 |
| Video pooling and projection on identical hidden states | 0.9999992 | 0.9999981 |
| Full image encoder, CPU vs GPU | 0.9953839 | 0.9267896 |
| Full video encoder, CPU vs GPU | 0.9717389 | 0.8104897 |
| Full image encoder, two CPU summation orders | 0.9933251 | 0.8704598 |
| Full video encoder, two CPU summation orders | 0.9875417 | 0.9248376 |

**Known difference.** Full vision features vary across implementations. Even reordering the CPU dot products changes the final features. The default comparison asserts individual-layer and isolated projector tolerances, and reports the full-forward similarity. Passing `--strict` applies the same mean > 0.99 and minimum > 0.95 thresholds to the full forward. That stricter comparison fails on this fixture. Use the media tests as separate functional checks.

## Diagnostics

The host tests also passed in a separate Debug build with AddressSanitizer and UndefinedBehaviorSanitizer. Compute Sanitizer reported zero memory or synchronization errors and zero race hazards on the quick isolated kernel tests. The optional microbenchmarks measure synthetic data, without tokenization, full layer scheduling or sampling.

```bash
for mode in memcheck synccheck racecheck; do
  compute-sanitizer --tool "$mode" --error-exitcode 17 build/glimmer-kernels quick
done
compute-sanitizer --tool memcheck --error-exitcode 17 build/glimmer-pages

cmake --build build --target glimmer-attn-bench glimmer-dense-bench glimmer-vision-bench --parallel 8
build/glimmer-attn-bench
build/glimmer-dense-bench
build/glimmer-vision-bench
build/glimmer-vision-bench --dump | sha256sum
```
