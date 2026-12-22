# RTX 4090 serving data

These JSON Lines files back the [interactive chart](../../serving-4090.html) and [serving guide](../../serving.md). They contain synthetic inputs or task labels, generated answer hashes, timings and token counts. The retrieval files include the short answers themselves. No captured conversations are required.

## Controls

- `before-*` uses the single-session executable preserved before this round of changes. Its SHA-256 is `d298f1a6a261bace9a74220dc6afca95c316d5f2af5630a2c0eab2a7cd1eab2f`. Its concurrency test contains a cold group and two repeats at each client count. The single cache can switch documents between requests.
- `alternating-*` is an intermediate scheduler that already batches decodes and stores independent caches. It alternates document prefill and decode in separate passes. Only the two overlap benchmarks use this control.
- `queued-arrival` uses the scheduler before it could overlap a new small request with an in-flight pass. The executable SHA-256 is `f9aa36c8c86cbd16f92275e5532508ddd779ce58aefe9d1924e68139bd814245`.
- `queued-arrival-large` uses the scheduler with priority for final spans up to 256 rows and decode steps, before it could also interrupt a document for a longer tool result. The executable SHA-256 is `9bc44f4389ca1827544ed116a2d58a292c96ddfb388efc17b51e87d3d3d3e026`.
- `fifo-*` uses the scheduler that already supports priority streams and continuous batching but takes competing document chunks in arrival order. Its executable SHA-256 is `73742990ef0ebf4d52a9380048f129eb3b745dfce838d1a82fb8c010ad80c4f1`.
- `large-chunks-late` uses the development scheduler with a 208-row sustained chunk limit for a single decoder. Its SHA-256 is `bd9b41ffeda44a2211144cea599fa3beb2c3e0d74014cb8fe795997ce1b7be0f`.
- `small-chunks-file` uses the scheduler that starts every interleaved prompt with small chunks, including cached tool results. Its SHA-256 is `358ba4a90a28274efbb30853ed7b66800ba57a2aa705ccf40cf096d9c1ec7012`.
- `arrival-order-burst*` admits ready requests in arrival order. The runs used two and five RAM slots. The executable SHA-256 is `b2ec8036a2d5d56009e882243bff978ed0a65252a6755ec80e871e4147a03e92`.
- `arrival-order-seven` and `resident-seven` are a separate scheduling comparison. Both used five RAM slots and seven repeat rounds, with the same nine requests and verification of each response. Their executable hashes are `3dda6921f883ba6e47ea6e5ce69528d0bb6eee3bf48bdede61ecc8ff32e11097` and `7d8f8c16dc5148e2cd46dc0b715b8b232ea189dc63230156ac41b7549c872f46`. Use `python3 -B tests/queue_burst.py --rounds 7` on the current build to repeat this workload. These development logs have per-request measurements and omit the newer per-group usage counters.
- `final-*` uses the updated server with the official INT4 model, DFlash-2 and fast prefill. The executable SHA-256 is `7d8f8c16dc5148e2cd46dc0b715b8b232ea189dc63230156ac41b7549c872f46`. The serial groups for repeated prompts keep every active conversation cached. They isolate the effect of simultaneous service from the effect of keeping several independent prefixes.

## Files

| Suffix | What the log measures |
| --- | --- |
| `serving` | One, two and four independent clients near 16K each |
| `burst`, `burst-5` | Nine simultaneous requests with different 24K documents. Each run fills four execution slots and five queue places, then repeats twice. The server keeps up to two or five evicted prompts in RAM. |
| `4x256` | Four independent prompts near 261,120 tokens each |
| `readers` | Four unrelated documents of 12K, 32K, 64K and 128K tokens, sent together without cache hits |
| `hybrid` | One near 1,047,552 tokens alongside three near 16K |
| `coding`, `agent` | Multi-turn Chat Completions with tool calls and synthetic file results |
| `coding-clients` | Four coding clients running in series, then simultaneously, each with its own repository, seed and session key. Each group starts with empty caches. |
| `mixed` | Eight paired continuations at each of three growing prefix sizes |
| `32k`, `64k`, `128k`, `256k`, `512k`, `768k`, `1m` | Seed 31415, 24 questions of each of three types on a ledger. The first question starts with an empty cache at each size. |
| The same suffixes with `-decode` | Eight generation tasks on each ledger with drafting off and automatic. The previous build has paired controls for 256K and 1M. |
| `shared-256k`, `shared-1m` | An origin prompt, three branches, then all four streams together and in serial control runs |
| `live-256k`, `live-1m` | Four clients arriving during the initial ledger read. At 256K the control repeats the whole prefill for each request. At 1M the solo tasks provide the answer checks. |
| `overlap64`, `sustained` | Document arrival while one or three clients stream, with one reply each or repeated requests until the document finishes |
| `file` | An extra 4K of input after a 24K cached prompt while one or three other clients stream |
| `late` | One continuously active stream while a second client adds a long tool result near the 256K limit |
| `arrival` | Eight small uncached requests spaced across an ongoing 261K prefill |
| `arrival-large` | The same test with 5,314 input tokens per request |
| `unrestricted` | Three trials of 12 top-k, sampler and frequency penalty combinations |
| `repetition` | Off, DFlash-2 alone and automatic proposal selection on four structured tasks |

## Verification

The [stress test](../../../tests/session_soak.py) produced [one row per round](soak.jsonl) with `--cycles 16`. Another [16 rounds](soak-separate.jsonl) used `--separate-question`. Each run checks 64 responses and one interrupted stream per round on the same running server. The [validation guide](../../validation.md#switching-apis-under-sustained-load) describes the comparison and the [test record](verification.json) contains the totals and file hashes. The [first log summary](soak-rates.txt) and [second log summary](soak-separate-rates.txt) cover the last 1,024 completed requests, excluding the 24 reference answers. To reproduce these two runs from the project directory, give each its own output paths.

```bash
work=$(mktemp -d)
python3 -B -u tests/session_soak.py --cycles 16 >"$work/joined.jsonl" 2>"$work/joined.log"
python3 -B -u tests/session_soak.py --cycles 16 --separate-question >"$work/separate.jsonl" 2>"$work/separate.log"
./run-glimmer.sh report --by-context --last 1024 "$work/joined.log"
./run-glimmer.sh report --by-context --last 1024 "$work/separate.log"
```

The [comparison tables](results.md) cover the 29 main benchmark groups. The [GPU observations](gpu-samples.json) summarize a separate read-only sample of the whole GPU once per second during these runs. They start partway through `live-1m` and `serving`. Each group lists its sample count. Minimum free memory and maximum temperature use all observations. The reported medians for power and clocks include only observations at 90% GPU utilization or higher. These measurements include other desktop activity and can miss short peaks.

Run `python3 -B tools/serving_results.py` from the project root to compare outputs and print the tables. The report checks the arguments and result hashes in [runs.jsonl](runs.jsonl) and compares the executable hash with the [integration test record](verification.json). See [reproduction instructions](../../serving.md#reproduce-the-comparison) to collect new results.

Rates for simultaneous clients use group wall time. Serial rates use the combined serial time. First text is measured on the client. The gap statistic takes the 95th percentile of intervals between content events within each request. A single event can contain multiple tokens. Free VRAM is sampled after each group and can miss transient peaks.

