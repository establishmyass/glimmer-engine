# Glimmer 1.5 30B on one RTX 4090

[Current server results](serving.md) · [Explore the earlier chart](context-4090.html) · [Short replies, copies and edits](validation.md#complete-replies) · [Run the tests](#reproduce)

All measurements use this PC, Meta’s official INT4 target and the matching DFlash-2 assistant. They cover one active sequence. The [hardware and verification report](validation.md) gives the software versions, hardware and remaining numerical differences.

The server defaults to **256K** (262,144 total positions). Select **Engine → Context window → 1M** in the browser or run `./run-glimmer.sh context 1M`. The new capacity is 1,048,576 positions. Return with `./run-glimmer.sh context 256K`. The limit includes formatting, attachments, reasoning and generated text. A 262,144-token prompt in these tables uses the larger allocation so there is room to answer.

**For a coding harness, start with the [long-context API measurements](agents.md).** They cover fast prefill with all keys, questions against a warm cache, file reads with Pi and retrieval quality. The 13-point sweep below records earlier reference-precision builds. A near-million-token prefill took 14 min 57 s, down from 32 min 2 s. The corresponding times at 262,144 input tokens were 100.61 s and 166.25 s.

For text-only replies, **Direct answer** can shorten the wait for visible text. Leave it off for tool use. Reuse the document at the start of the conversation and place new questions after it. The model can spend thousands of tokens on internal reasoning when you select a higher effort.

## Full attention

Rates are tokens per second. **Prefill** covers all input positions from zero. **Last 512** measures only the final 512 inputs when the earlier positions are already cached. **Decode off** generates one token at a time with drafting disabled. **Auto** uses the assistant and verifies its proposals with the target. Prose uses temperature 1 with the original seeded sampler. Code uses greedy decoding.

| Prompt tokens | Prefill | Last 512 | Decode off | Auto prose | Auto code | Prefill time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 7,089 | 7,089 | 62.1 | 161.3 | 310.5 | 0.07 s |
| 1,024 | 7,079 | 6,482 | 62.0 | 183.3 | 302.3 | 0.14 s |
| 2,048 | 6,521 | 6,003 | 61.4 | 157.2 | 312.3 | 0.31 s |
| 4,096 | 6,199 | 6,194 | 61.2 | 155.0 | 288.1 | 0.66 s |
| 8,192 | 6,027 | 5,394 | 60.9 | 163.5 | 316.8 | 1.36 s |
| 16,384 | 5,822 | 5,060 | 60.6 | 158.5 | 185.1 | 2.81 s |
| 32,768 | 5,427 | 4,505 | 60.3 | 130.5 | 188.4 | 6.04 s |
| 65,536 | 4,788 | 3,727 | 59.9 | 140.3 | 280.3 | 13.69 s |
| 131,072 | 3,714 | 2,438 | 58.9 | 126.1 | 234.8 | 35.29 s |
| 262,144 | 2,606 | 1,687 | 56.7 | 111.2 | 228.9 | 100.61 s |
| 524,288 | 1,799 | 1,115 | 53.3 | 96.5 | 163.1 | 291.47 s |
| 786,432 | 1,411 | 841 | 50.1 | 89.1 | 173.3 | 557.24 s |
| 1,048,064 | 1,168 | 686 | 47.4 | 86.6 | 145.4 | 897.17 s |

### How much fits in the default window

A [separate run](context-256k-limit.jsonl) set the maximum to 262,144 and used 261,632 input tokens. This left 512 positions for the reply. Reading the input from zero took **98.62 s** (2,653 tokens/s). Replaying just the last 512 inputs took 293 ms. Decode reached 56.6 tokens/s with drafting off. With Auto it reached 111.1 for sampled prose and 227.6 for greedy Python. With the browser’s sampler at temperature 1, the corresponding Auto rates were 117.3 and 146.8.

### Change from the previous engine

The [earlier build](context-4090-baseline.jsonl) and [current build](context-4090.jsonl) processed the same log, task suffixes and seeds with the same 1M capacity. Each speedup divides the new rate by the previous rate. The previous build used 512-token prompt batches. The current one adjusts them as the context grows. This comparison includes the effects of all the changes together.

| Prompt | Prefill | Last 512 | Decode off | Auto prose | Auto code | Time saved on fresh input |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1.51× | 1.51× | 1.11× | 2.03× | 1.56× | 0.04 s |
| 4,096 | 1.48× | 1.54× | 1.10× | 1.72× | 1.74× | 0.32 s |
| 32,768 | 1.56× | 1.45× | 1.10× | 1.69× | 1.78× | 3.38 s |
| 131,072 | 1.57× | 1.45× | 1.10× | 2.43× | 1.58× | 20.15 s |
| 262,144 | 1.65× | 1.72× | 1.10× | 2.17× | 1.85× | 65.64 s |
| 524,288 | 1.90× | 2.05× | 1.09× | 2.03× | 1.78× | 261.75 s |
| 1,048,064 | 2.14× | 2.34× | 1.08× | 2.12× | 1.97× | 1,025.03 s |

The 52-layer target is dense. For each ordinary decode step, the GPU still reads about 13.7 GB of packed matrices. The INT4 weights fit in VRAM, but bringing those values to the compute units consumes most of a step. Speculation shares those reads across candidate tokens. Code, repeated text and constrained structure can admit longer verified runs than open-ended prose. In addition, 13 layers read the whole context. That work grows with prompt length at each new step. A fresh long prefill must pay for the earlier positions at every step.

### Comparison with the local ingine-4090 run

The measurements in the local `ingine-4090/README.md` used a different model and workload. Inkling 2 Mini used routed experts and DSpark. The recorded run with the supplied ablation read 261,145 new tokens in 37.24 s to first output and decoded at 220.3 tokens/s. The separate 270.8 tokens/s figure was a replay across eight workloads. Those are historical results from that project.

Glimmer on this machine took 99.29 s to first output on a [fresh 261,980-token lookup](validation.md#long-context-behavior). The 52 dense layers and 13 full-attention layers contribute to that gap. The separate 261,632-token DFlash-2 result above shows why the type of output matters too. The two projects used different tokenizers, prompts, output lengths and decoding policies. Their measurements cannot isolate the speed of the CUDA implementations.

### Sampled code and prose

Here both tasks use temperature 1, top-k 64 and top-p 0.95. This is the Gumbel sampler used by the chat when no seed is provided. The benchmark fixes seed 203 for comparison. The direct-answer formatting skips hidden reasoning, which can take much longer than the visible answer. The browser starts with Medium reasoning unless you have changed it.

| Prompt tokens | Prefill | Last 512 | Decode off | Auto prose | Auto code | Prefill time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 7,047 | 7,047 | 62.1 | 186.5 | 251.8 | 0.07 s |
| 1,024 | 7,048 | 6,431 | 62.0 | 183.3 | 317.6 | 0.15 s |
| 2,048 | 6,479 | 5,866 | 61.4 | 169.1 | 349.5 | 0.32 s |
| 4,096 | 6,209 | 6,274 | 61.2 | 158.2 | 261.2 | 0.66 s |
| 8,192 | 6,032 | 5,455 | 60.9 | 160.3 | 277.2 | 1.36 s |
| 16,384 | 5,820 | 5,033 | 60.6 | 149.5 | 231.1 | 2.81 s |
| 32,768 | 5,429 | 4,588 | 60.2 | 145.7 | 276.9 | 6.04 s |
| 65,536 | 4,788 | 3,699 | 59.8 | 133.5 | 225.7 | 13.69 s |
| 131,072 | 3,714 | 2,401 | 58.9 | 141.3 | 245.6 | 35.29 s |
| 262,144 | 2,606 | 1,692 | 56.7 | 116.3 | 165.8 | 100.61 s |
| 524,288 | 1,799 | 1,112 | 53.3 | 107.6 | 179.6 | 291.47 s |
| 786,432 | 1,411 | 841 | 50.1 | 99.9 | 137.8 | 557.24 s |
| 1,048,064 | 1,168 | 684 | 47.4 | 78.5 | 138.5 | 897.18 s |

### Measurement details

- The [native benchmark](../tools/bench_context.cpp) grows a numbered equipment log from an empty cache, stops at each requested length and branches to two questions. One asks for a Python LRU cache and unit tests. The other asks why the sky changes color. Both use direct-answer formatting with a fixed date.
- The prefix timer adds the measured times for each new input batch. The batch limit starts at 2,048, then falls to 1,024 at 65,536 positions and 512 at 196,608. For each row and sampler, the benchmark adds the median of twelve final 512-token batches including the output head. It excludes decoding, rolling back and retesting. The next row grows the underlying log, without the question. All earlier positions were computed on this GPU.
- There are 13 lengths × 2 sampling configurations × 2 tasks × 2 draft modes × 3 rounds. Draft modes alternate. Each task uses the same seed in both modes. The test checks equality of visible bytes and token counts within each set of six. The off column is the median of six off rates across both tasks. Each Auto column is the median of three.
- Each run requests 129 output tokens. The first comes from the prefill logits. Rates divide subsequent tokens by decode time, which includes first-token sampling, drafting, verification, fallback and target sampling. These are excerpts, with no claim of task accuracy. The timers exclude checkpoint loading, tokenization, HTTP and rendering. The tests below include HTTP and tokenization.
- All 312 excerpts reached 129 tokens. Across the two samplers, the largest absolute deviation of a decode rate from its three-run median was 1.80%.
- A [separate 4K check](context-256k-check.jsonl) at the default 256K capacity measured 6,104 input tokens/s and 61.2 output tokens/s with drafting off. The 1M allocation at the same prompt length measured 6,199 and 61.2. Reserving 1M increases the KV allocation by 3,120 MiB, from 1,196 MiB to 4,316 MiB. A larger reservation alone does not read any extra context.

## New questions and repeated requests

The [paired API test](agents.md#fresh-input-and-streaming) times eight new follow-ups and eight exact repeats against each of two long ledgers. The [raw data](benchmarks/ledger-decode.jsonl) records client waits, output hashes and gaps between text events. A repeat reuses all prompt logits. A new question requires evaluating its changed suffix against the populated KV cache.

## Time to first visible text

A separate [latency test](../tests/latency.py) runs a direct, greedy Python request on the 256K server. The timer starts before the client sends the request and ends at the first nonempty content event. It includes loopback HTTP, JSON, tokenization and model work. Each number is a median. The arrows go from the [previous engine](latency-4090-baseline.jsonl) to the [current one](latency-4090.jsonl).

| Prompt | State | Runs | First text (ms) | P95 gap (ms) | Max gap (ms) | Total (ms) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 185 | reload | 3 | 1,303.48 → 854.48 | 29.59 → 20.88 | 34.25 → 27.68 | 1,861.71 → 1,302.39 |
| 185 | uncached | 5 | 47.14 → 29.70 | 29.57 → 21.03 | 31.44 → 22.35 | 598.83 → 305.16 |
| 185 | reused | 5 | 18.18 → 0.46 | 29.56 → 20.93 | 30.93 → 21.06 | 569.50 → 273.25 |
| 4,092 | uncached | 5 | 986.44 → 671.37 | 30.84 → 22.60 | 55.56 → 34.40 | 1,607.80 → 979.10 |
| 4,092 | reused | 5 | 18.80 → 0.48 | 30.86 → 22.61 | 49.74 → 22.92 | 633.93 → 294.96 |
| 32,792 | uncached | 5 | 9,429.96 → 6,025.97 | 32.62 → 22.48 | 54.83 → 33.89 | 10,003.96 → 6,371.01 |
| 32,792 | reused | 5 | 22.28 → 1.07 | 32.52 → 22.47 | 52.79 → 22.60 | 591.48 → 332.66 |

- **Reload** explicitly releases the weights from the GPU first. The OS file cache is warm. A cold disk read or first CUDA process startup can take longer.
- **Uncached** keeps the model loaded and clears the prompt. **Reused** repeats the prompt with the model resident. The test checks hashes across conditions and builds.
- **P95 gap** and **max gap** describe pauses between visible events in a response. **Total** includes the whole stream to its end. Times exclude browser painting. A direct request is the most informative measure of engine delay. With reasoning enabled, compare `first_token_ms` and `first_text_ms` in the [API timings](api.md) to separate model startup from time spent before the visible reply.

## Public prompts

The [public prompt test](../tests/public_benchmark.py) extracts nine tasks from the [Glimmer Turbo benchmark](https://github.com/NevermindNilas/glimmer-turbo/blob/ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c/bench/bench.py) as data. The longer task contains the first 90,000 characters of [a pinned llama.cpp source file](https://github.com/ggml-org/llama.cpp/blob/e922afc6eaafefa3aafe1ef5a806643171b46841/src/llama-kv-cache.cpp). All columns run our own local engine. No throughput reported by another project is included.

The Direct answer run uses three seeds per prompt, 1 to 3, temperature 1, top-k 64, top-p 0.95, inverse-CDF sampling and a 700-token limit. Rates aggregate timed tokens and seconds over the three seeds. **Previous** and **Current** both use Auto. **Off** uses the current build with the assistant disabled for the request.

| Task | Timed tokens | Previous | Current | Off |
| :--- | ---: | ---: | ---: | ---: |
| write code | 2,097 | 78.3 | 328.0 | 62.1 |
| edit code | 1,419 | 324.3 | 531.2 | 62.1 |
| explain code | 2,097 | 77.0 | 221.8 | 62.0 |
| math | 1,213 | 115.8 | 432.7 | 62.1 |
| json | 2,097 | 216.3 | 383.6 | 62.1 |
| shell | 2,097 | 90.7 | 269.4 | 62.1 |
| prose | 1,895 | 55.9 | 146.0 | 62.1 |
| advice | 2,070 | 57.6 | 148.6 | 62.1 |
| long context | 2,009 | 70.8 | 207.0 | 60.3 |
| All | 16,994 | 85.0 | 238.7 | 61.9 |

All 27 Direct answer runs produced visible text and 11 stopped within 700 tokens. Sixteen hit the limit. The other configuration, the API default of extra-high reasoning with the same output budget, measured 78.0 → 208.2 tokens/s. **None of those 27 replies reached visible text.** In that run 18,819 tokens were counted as hidden reasoning. Its rates describe generation work and should not be used to estimate the time to a visible answer.

[Raw public runs](benchmarks) include input length, output length, visible choice digest, finish reason and reasoning count. The comparison checks identical input length, output counts, finish reasons and visible choices. The hidden deliberation is withheld, so identical token counts do not establish identical internal text.

## Experimental sparse prefill

The default always uses full attention in the global layers. For a long text document, you can opt in through **Engine → Long text prefill**, `--sparse-prefill` or `"sparse_prefill": true` for one HTTP request. The shortcut applies to eligible text prompts from 43,008 tokens. It can change answers. Changing modes invalidates incompatible cache positions. Image and video requests keep full attention.

The [algorithm notes](../RESEARCH.md#performance-work-on-the-rtx-4090) explain which layers and positions are selected. Full attention is preserved in two global layers, at the beginning and end of the prompt and for all decoding steps. A token whose state was computed approximately during prefill may still affect later generation.

The [retrieval comparison](agents.md#retrieval) found 42 correct numeric responses out of 72 at 1M with sparse prefill alone and 69 with the reference engine. Combining fast and sparse prefill gave 35. Use the full key set when facts from the whole document matter.

## Reproduce

Run from `~/Developments/glimmer-engine` with the GPU free. The tests create independent processes and leave the running server's settings unchanged. The full sweep and near-limit checks require sustained GPU time. Each pair of retrieval runs reads the whole document independently.

```bash
./run-glimmer.sh unload
cmake --build build --target glimmer glimmer-context-bench --parallel 8
build/glimmer-context-bench 1048064 3 --include-gumbel > build/context.jsonl
python3 -B tools/context_report.py build/context.jsonl --through 1048064
python3 -B tools/context_report.py build/context.jsonl --through 1048064 --gumbel
python3 -B tools/context_report.py build/context.jsonl --csv > build/context.csv

build/glimmer-context-bench 4096 3 4096 --include-gumbel > build/capacity.jsonl
python3 -B tools/context_report.py build/capacity.jsonl --first 4096 --through 4096

build/glimmer-context-bench 261632 3 261632 --include-gumbel > build/default.jsonl
python3 -B tools/context_report.py build/default.jsonl --first 261632 --through 261632
python3 -B tests/reasoning_latency.py > build/reasoning.jsonl
python3 -B tools/reasoning_report.py build/reasoning.jsonl

python3 -B tests/latency.py --lengths 0 4096 32768 --rounds 5 --reloads 3 > build/latency.jsonl
python3 -B tools/latency_report.py build/latency.jsonl --baseline docs/latency-4090-baseline.jsonl
python3 -B tests/workloads.py --lengths 4096 32768 131072 261120 524288 1047552 > build/workloads.jsonl
python3 -B tools/workload_report.py build/workloads.jsonl
```

For a quick check, run `build/glimmer-context-bench 8192 1 > build/short.jsonl` and `python3 -B tools/context_report.py build/short.jsonl --rounds 1 --through 8192`. The optional third positional argument selects the first checkpoint. The GPU always computes the prefix from zero.

### Public task inputs

```bash
mkdir -p build/public
curl -fsSL https://raw.githubusercontent.com/NevermindNilas/glimmer-turbo/ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c/bench/bench.py -o build/public/bench.py
curl -fsSL https://raw.githubusercontent.com/ggml-org/llama.cpp/e922afc6eaafefa3aafe1ef5a806643171b46841/src/llama-kv-cache.cpp -o build/public/llama-kv-cache.cpp
python3 -B tests/public_benchmark.py --directory build/public --direct > build/direct-current.jsonl
python3 -B tests/public_benchmark.py --directory build/public --direct --draft off > build/direct-off.jsonl
python3 -B tests/public_benchmark.py --compare build/direct-{current,off}.jsonl
```

Omit `--direct` in both runs to measure the default chat API reasoning behavior. The script verifies both source checksums and parses the prompt data without executing the downloads.

### Retrieval and edits

```bash
mkdir -p build/retrieval
for ctx in 256K 1M; do
  for mode in full sparse; do
    args=(--context "$ctx")
    if [[ $mode == sparse ]]; then args+=(--sparse-prefill); fi
    python3 -B tests/records.py "${args[@]}" --edit > "build/retrieval/records-$ctx-$mode.jsonl"
    python3 -B tests/linked_records.py "${args[@]}" --seed 31415 --count 24 > "build/retrieval/heldout-$ctx-$mode.jsonl"
    if [[ $ctx == 256K ]]; then
      python3 -B tests/linked_records.py "${args[@]}" --seed 479 --count 16 > "build/retrieval/linked-$ctx-$mode.jsonl"
    fi
  done
done
python3 -B tools/retrieval_report.py --paired build/retrieval/*.jsonl
```

### Rebuild the chart from the archived data

```bash
python3 -B tools/context_chart.py docs/context-4090-baseline.jsonl docs/context-4090.jsonl build/chart.html \
    --latency docs/latency-4090-baseline.jsonl docs/latency-4090.jsonl \
    --workloads docs/benchmarks/ledger-decode.jsonl --retrieval docs/retrieval/heldout-*.jsonl \
    --reasoning docs/benchmarks/reasoning.jsonl
```
