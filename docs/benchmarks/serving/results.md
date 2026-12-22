# Glimmer serving benchmark results

Checked the arguments and result hashes of 29 workloads.

Each table names its source log. Files marked `before` use the previous server. Files marked `final` use the tested build. Other named controls isolate individual changes. Group output rates count generated tokens per second of wall time. Single-client decode rates exclude the first token. First text is timed at the streaming client. A stream event can contain several tokens.

## Fresh ledgers and cached continuations

Off and Auto are decode tok/s across all eight tasks. Code and Sampled use automatic drafting. First text and Repeat are medians for changed and unchanged prompts. The gap column gives the median of per-response 95th percentile event gaps.

### 32K retrieval

final-32k.jsonl took 5.41 s for 32,137 input tokens at 5,943.0 tok/s. Numeric 68/72, exact 57/72.

### final-32k-decode.jsonl

| Prompt | Off | Auto | Code | Sampled | New tokens | First text | Repeat | p95 gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,144–32,152 | 64.0 | 162.0 | 294.6 | 127.0 | 32–42 | 21.28 ms | 0.86 ms | 20.63 ms |

### 64K retrieval

final-64k.jsonl took 11.23 s for 64,837 input tokens at 5,771.8 tok/s. Numeric 71/72, exact 52/72.

### final-64k-decode.jsonl

| Prompt | Off | Auto | Code | Sampled | New tokens | First text | Repeat | p95 gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64,844–64,852 | 63.6 | 163.8 | 279.6 | 129.7 | 32–42 | 23.48 ms | 1.22 ms | 21.54 ms |

### 128K retrieval

final-128k.jsonl took 24.48 s for 130,217 input tokens at 5,319.2 tok/s. Numeric 70/72, exact 53/72.

### final-128k-decode.jsonl

| Prompt | Off | Auto | Code | Sampled | New tokens | First text | Repeat | p95 gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 130,224–130,232 | 62.5 | 143.7 | 226.1 | 116.2 | 32–42 | 27.85 ms | 1.86 ms | 23.33 ms |

### 256K retrieval

before-256k.jsonl took 60.18 s for 261,597 input tokens at 4,346.7 tok/s. Numeric 68/72, exact 52/72.
final-256k.jsonl took 56.50 s for 261,597 input tokens at 4,630.4 tok/s. Numeric 68/72, exact 52/72.

### before-256k-decode.jsonl

| Prompt | Off | Auto | Code | Sampled | New tokens | First text | Repeat | p95 gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 261,604–261,612 | 60.3 | 133.8 | 229.9 | 106.2 | 32–42 | 43.88 ms | 3.50 ms | 23.01 ms |


### final-256k-decode.jsonl

| Prompt | Off | Auto | Code | Sampled | New tokens | First text | Repeat | p95 gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 261,604–261,612 | 60.3 | 135.7 | 232.9 | 107.8 | 32–42 | 37.90 ms | 3.37 ms | 22.66 ms |

### 512K retrieval

final-512k.jsonl took 142.47 s for 523,717 input tokens at 3,675.9 tok/s. Numeric 70/72, exact 51/72.

### final-512k-decode.jsonl

| Prompt | Off | Auto | Code | Sampled | New tokens | First text | Repeat | p95 gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 523,724–523,732 | 56.7 | 123.6 | 201.0 | 99.7 | 32–42 | 54.50 ms | 5.33 ms | 25.46 ms |

### 768K retrieval

final-768k.jsonl took 257.98 s for 785,837 input tokens at 3,046.1 tok/s. Numeric 69/72, exact 47/72.

### final-768k-decode.jsonl

| Prompt | Off | Auto | Code | Sampled | New tokens | First text | Repeat | p95 gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 785,844–785,852 | 53.4 | 109.2 | 171.7 | 88.6 | 32–42 | 71.81 ms | 7.53 ms | 28.37 ms |

### 1M retrieval

before-1m.jsonl took 456.53 s for 1,047,957 input tokens at 2,295.5 tok/s. Numeric 71/72, exact 42/72.
final-1m.jsonl took 403.48 s for 1,047,957 input tokens at 2,597.3 tok/s. Numeric 71/72, exact 42/72.

### before-1m-decode.jsonl

| Prompt | Off | Auto | Code | Sampled | New tokens | First text | Repeat | p95 gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,047,964–1,047,972 | 50.5 | 104.3 | 161.2 | 84.5 | 32–42 | 104.09 ms | 10.23 ms | 31.33 ms |


### final-1m-decode.jsonl

| Prompt | Off | Auto | Code | Sampled | New tokens | First text | Repeat | p95 gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,047,964–1,047,972 | 50.4 | 105.3 | 162.9 | 85.3 | 32–42 | 87.87 ms | 10.05 ms | 31.15 ms |

## Growing a document within one session

### before-mixed.jsonl

| Prompt | Off | Auto | Code | Sampled | New tokens | First text | Repeat | p95 gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,757–32,765 | 64.0 | 172.4 | 312.6 | 133.5 | 32–40 | 23.58 ms | 0.84 ms | 20.93 ms |
| 131,082–131,090 | 62.6 | 151.7 | 265.0 | 118.9 | 32–40 | 56.10 ms | 1.70 ms | 23.53 ms |
| 261,124–261,132 | 60.4 | 129.8 | 218.0 | 102.9 | 32–40 | 42.41 ms | 3.18 ms | 22.90 ms |

| Target | Reused | Evaluated | Prefill | New input tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 0 | 32,761 | 5.64 s | 5,810 |
| 131,072 | 24,576 | 106,510 | 21.41 s | 4,975 |
| 261,120 | 122,880 | 138,248 | 36.60 s | 3,777 |


### final-mixed.jsonl

| Prompt | Off | Auto | Code | Sampled | New tokens | First text | Repeat | p95 gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,757–32,765 | 64.0 | 175.1 | 317.8 | 135.5 | 32–40 | 20.99 ms | 0.98 ms | 20.70 ms |
| 131,082–131,090 | 62.5 | 153.4 | 269.7 | 120.1 | 32–40 | 27.74 ms | 1.61 ms | 23.33 ms |
| 261,124–261,132 | 60.4 | 131.4 | 220.2 | 104.2 | 32–40 | 36.63 ms | 3.04 ms | 22.68 ms |

| Target | Reused | Evaluated | Prefill | New input tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 0 | 32,761 | 5.51 s | 5,949 |
| 131,072 | 24,576 | 106,510 | 20.44 s | 5,210 |
| 261,120 | 122,880 | 138,248 | 33.82 s | 4,087 |

## Tool calls and coding sessions

### before-agent.jsonl

| Turn | Prompt | Wait for tool | File tokens | Newly processed | Wait for text |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 200,740 | 42.706 s | 1,013 | 1,099 | 0.501 s |
| 2 | 201,875 | 0.197 s | 4,089 | 4,176 | 1.339 s |
| 3 | 206,087 | 0.169 s | 16,384 | 16,471 | 4.629 s |
| 4 | 222,593 | 0.181 s | 32,772 | 32,859 | 9.466 s |

The 8 requests took 59.19 s in total.
Generated 382 tokens at 407.0 decode tok/s with 85.1% prompt reuse.
The median wait for a subsequent tool call was 181 ms.

### final-agent.jsonl

| Turn | Prompt | Wait for tool | File tokens | Newly processed | Wait for text |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 200,740 | 40.686 s | 1,013 | 1,099 | 0.474 s |
| 2 | 201,875 | 0.192 s | 4,089 | 4,176 | 1.245 s |
| 3 | 206,087 | 0.164 s | 16,384 | 16,471 | 4.279 s |
| 4 | 222,593 | 0.177 s | 32,772 | 32,859 | 8.681 s |

The 8 requests took 55.90 s in total.
Generated 382 tokens at 411.0 decode tok/s with 85.1% prompt reuse.
The median wait for a subsequent tool call was 177 ms.

### before-coding.jsonl

| Turn | Prompt | Wait for tool | File tokens | Newly processed | Wait for text |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 17,163 | 3.192 s | 1,039 | 1,132 | 1.760 s |
| 2 | 18,884 | 0.467 s | 2,070 | 2,162 | 1.708 s |
| 3 | 21,761 | 0.377 s | 4,131 | 4,226 | 2.008 s |
| 4 | 26,967 | 0.337 s | 1,037 | 1,128 | 0.434 s |
| 5 | 29,087 | 0.430 s | 2,076 | 2,169 | 0.710 s |
| 6 | 32,228 | 0.396 s | 2,064 | 2,156 | 3.721 s |

The 12 requests took 27.85 s in total.
Generated 7,373 tokens at 341.6 decode tok/s with 88.7% prompt reuse.
The median wait for a subsequent tool call was 396 ms.

### final-coding.jsonl

| Turn | Prompt | Wait for tool | File tokens | Newly processed | Wait for text |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 17,163 | 3.141 s | 1,039 | 1,132 | 1.742 s |
| 2 | 18,884 | 0.468 s | 2,070 | 2,162 | 1.680 s |
| 3 | 21,761 | 0.372 s | 4,131 | 4,226 | 1.972 s |
| 4 | 26,967 | 0.324 s | 1,037 | 1,128 | 0.428 s |
| 5 | 29,087 | 0.414 s | 2,076 | 2,169 | 0.697 s |
| 6 | 32,228 | 0.399 s | 2,064 | 2,156 | 3.671 s |

The 12 requests took 27.46 s in total.
Generated 7,373 tokens at 345.7 decode tok/s with 88.7% prompt reuse.
The median wait for a subsequent tool call was 399 ms.

### final-coding-clients.jsonl

| Mode | Wall time | Tokens | Output/s | Reuse | Tool wait | First text | p95 gap | Slowest session | Peak batch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial | 116.78 s | 31,527 | 270.0 | 88.8% | 391 ms | 1507 ms | 20.5 ms | 30.62 s | 1 |
| concurrent | 70.76 s | 31,527 | 445.6 | 88.8% | 664 ms | 3417 ms | 33.9 ms | 70.76 s | 4 |

## Independent sessions and queued work

### before-serving.jsonl

| Clients | Phase | Rounds | Aggregate tok/s | First text p50 | Slowest first text | Prompt reuse | Min free VRAM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | cold | 1 | 70.4 | 2766.37 ms | 2766.37 ms | 0.00% | 6,530 MiB |
| 1 | repeat | 2 | 298.3 | 0.56 ms | 0.66 ms | 100.00% | 6,530 MiB |
| 2 | cold | 1 | 69.9 | 4591.35 ms | 6411.93 ms | 0.00% | 6,530 MiB |
| 2 | repeat | 2 | 86.3 | 3221.80 ms | 6460.30 ms | 25.00% | 6,530 MiB |
| 4 | cold | 1 | 67.7 | 8998.00 ms | 14486.93 ms | 0.00% | 6,524 MiB |
| 4 | repeat | 2 | 67.7 | 8526.47 ms | 14261.27 ms | 0.00% | 6,524 MiB |

### final-serving.jsonl

| Clients | Phase | Rounds | Aggregate tok/s | First text p50 | Slowest first text | Prompt reuse | Min free VRAM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | cold | 1 | 71.9 | 2691.56 ms | 2691.56 ms | 0.00% | 7,426 MiB |
| 1 | repeat | 3 | 301.2 | 0.61 ms | 0.75 ms | 100.00% | 7,426 MiB |
| 1 | edit | 2 | 241.6 | 18.69 ms | 18.92 ms | 99.87% | 7,426 MiB |
| 1 | replay | 2 | 246.2 | 0.71 ms | 0.83 ms | 100.00% | 7,426 MiB |
| 2 | cold | 1 | 71.1 | 5666.68 ms | 6296.84 ms | 0.00% | 6,540 MiB |
| 2 | repeat | 3 | 463.8 | 0.65 ms | 1.11 ms | 100.00% | 6,526 MiB |
| 2 | serial | 3 | 294.8 | 0.63 ms | 0.79 ms | 100.00% | 6,526 MiB |
| 2 | edit | 2 | 394.6 | 21.78 ms | 22.26 ms | 99.87% | 6,520 MiB |
| 2 | replay | 2 | 306.6 | 0.82 ms | 0.95 ms | 100.00% | 6,514 MiB |
| 4 | cold | 1 | 68.8 | 9926.07 ms | 14009.12 ms | 0.00% | 5,192 MiB |
| 4 | repeat | 3 | 509.4 | 1.09 ms | 1.58 ms | 100.00% | 5,130 MiB |
| 4 | serial | 3 | 264.1 | 0.79 ms | 1.11 ms | 100.00% | 5,130 MiB |
| 4 | edit | 2 | 449.5 | 28.87 ms | 29.76 ms | 99.87% | 5,088 MiB |
| 4 | replay | 2 | 230.2 | 0.76 ms | 0.85 ms | 100.00% | 5,088 MiB |

### final-burst.jsonl · Four active and five waiting

| Phase | Rounds | Output/s | Reuse | First text p50 | Last first text | Longest queue wait | Parked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | 1 | 25.8 | 0.00% | 28.41 s | 44.15 s | 28.97 s | 1,418 MiB |
| repeat | 2 | 50.3 | 55.56% | 2.27 s | 22.74 s | 4.86 s | 1,496 MiB |

### final-burst-5.jsonl · Four active and five waiting

| Phase | Rounds | Output/s | Reuse | First text p50 | Last first text | Longest queue wait | Parked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | 1 | 25.9 | 0.00% | 28.87 s | 43.20 s | 29.72 s | 3,741 MiB |
| repeat | 2 | 352.9 | 100.00% | 0.94 s | 2.31 s | 2.19 s | 3,663 MiB |

### arrival-order-burst.jsonl · Four active and five waiting

| Phase | Rounds | Output/s | Reuse | First text p50 | Last first text | Longest queue wait | Parked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | 1 | 25.6 | 0.00% | 27.48 s | 44.62 s | 28.35 s | 1,496 MiB |
| repeat | 2 | 33.5 | 27.78% | 17.59 s | 36.11 s | 20.97 s | 1,418 MiB |

### arrival-order-burst-5.jsonl · Four active and five waiting

| Phase | Rounds | Output/s | Reuse | First text p50 | Last first text | Longest queue wait | Parked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | 1 | 25.8 | 0.00% | 27.74 s | 43.41 s | 28.15 s | 3,663 MiB |
| repeat | 2 | 335.8 | 100.00% | 1.04 s | 2.27 s | 2.12 s | 3,663 MiB |

### Queue order with five RAM slots, seven repeat bursts per policy

| Policy | GPU hits | RAM hits | Queue p50 | First text p50 | Last first text | Output/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arrival order | 9 | 54 | 882.7 ms | 987.6 ms | 2522.1 ms | 348.0 |
| Cached first, bounded | 22 | 41 | 762.2 ms | 921.7 ms | 2525.0 ms | 363.6 |

## Long documents and scheduling order

### final-hybrid.jsonl

| Clients | Phase | Rounds | Aggregate tok/s | First text p50 | Slowest first text | Prompt reuse | Min free VRAM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | cold | 1 | 2.4 | 9924.33 ms | 417696.70 ms | 0.00% | 1,152 MiB |
| 4 | repeat | 3 | 365.0 | 2.30 ms | 18.59 ms | 100.00% | 1,066 MiB |
| 4 | serial | 3 | 217.4 | 0.73 ms | 13.99 ms | 100.00% | 1,066 MiB |
| 4 | edit | 2 | 317.8 | 27.49 ms | 87.81 ms | >99.99% | 1,034 MiB |
| 4 | replay | 2 | 187.7 | 0.79 ms | 16.07 ms | 100.00% | 1,030 MiB |

### final-4x256.jsonl

| Clients | Phase | Rounds | Aggregate tok/s | First text p50 | Slowest first text | Prompt reuse | Min free VRAM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | cold | 1 | 4.4 | 182206.70 ms | 229188.21 ms | 0.00% | 1,490 MiB |
| 4 | repeat | 3 | 381.7 | 7.70 ms | 12.20 ms | 100.00% | 1,396 MiB |
| 4 | serial | 3 | 197.6 | 4.29 ms | 4.86 ms | 100.00% | 1,396 MiB |
| 4 | edit | 2 | 326.1 | 85.72 ms | 96.94 ms | >99.99% | 1,346 MiB |
| 4 | replay | 2 | 188.3 | 3.79 ms | 4.84 ms | 100.00% | 1,340 MiB |

### fifo-4x256.jsonl · Cold requests in seconds

| First text, earliest | Second | Third | Latest | Median | Group time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 223.80 | 223.84 | 225.02 | 225.12 | 224.43 | 227.35 |

### final-4x256.jsonl · Cold requests in seconds

| First text, earliest | Second | Third | Latest | Median | Group time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 132.72 | 136.72 | 227.70 | 229.19 | 182.21 | 230.52 |

### fifo-readers.jsonl · Cold requests in seconds

| First text, earliest | Second | Third | Latest | Median | Group time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6.93 | 20.80 | 32.90 | 47.85 | 26.85 | 48.94 |

### final-readers.jsonl · Cold requests in seconds

| First text, earliest | Second | Third | Latest | Median | Group time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3.93 | 13.19 | 29.87 | 47.06 | 21.53 | 48.14 |

## Document reading during active streams

### alternating-overlap64.jsonl

| Warm clients | Rounds | Warm replies | Warm tok/s | Slowest p95 gap | Document first text | Shared passes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 2 | 163.9 | 49.10 ms | 13.23 s | 0/187 |
| 3 | 2 | 6 | 206.2 | 84.67 ms | 15.16 s | 0/397 |

### final-overlap64.jsonl

| Warm clients | Rounds | Warm replies | Warm tok/s | Slowest p95 gap | Document first text | Shared passes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 2 | 300.8 | 25.79 ms | 12.80 s | 123/194 |
| 3 | 2 | 6 | 368.0 | 57.18 ms | 13.73 s | 179/238 |

### alternating-sustained.jsonl

| Warm clients | Rounds | Warm replies | Warm tok/s | Slowest p95 gap | Document first text | Shared passes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 sustained | 2 | 12 | 169.3 | 52.60 ms | 12.85 s | 0/512 |
| 3 sustained | 2 | 18 | 271.0 | 85.22 ms | 10.90 s | 0/512 |

### final-sustained.jsonl

| Warm clients | Rounds | Warm replies | Warm tok/s | Slowest p95 gap | Document first text | Shared passes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 sustained | 2 | 16 | 219.5 | 52.42 ms | 13.43 s | 559/736 |
| 3 sustained | 2 | 23 | 359.6 | 72.84 ms | 10.59 s | 384/388 |

### small-chunks-file.jsonl

| Warm clients | Rounds | Warm replies | Warm tok/s | Slowest p95 gap | Document first text | Shared passes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 2 | 288.3 | 26.97 ms | 2.42 s | 162/164 |
| 3 | 2 | 6 | 536.1 | 34.99 ms | 2.10 s | 102/106 |

### final-file.jsonl

| Warm clients | Rounds | Warm replies | Warm tok/s | Slowest p95 gap | Document first text | Shared passes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 2 | 280.4 | 27.59 ms | 1.41 s | 70/72 |
| 3 | 2 | 6 | 530.9 | 31.69 ms | 1.23 s | 36/40 |

### large-chunks-late.jsonl

| Warm clients | Rounds | Warm replies | Warm tok/s | Slowest p95 gap | Document first text | Shared passes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 sustained | 1 | 7 | 148.1 | 81.68 ms | 16.75 s | 270/284 |

### final-late.jsonl

| Warm clients | Rounds | Warm replies | Warm tok/s | Slowest p95 gap | Document first text | Shared passes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 sustained | 1 | 9 | 172.4 | 61.92 ms | 19.27 s | 349/408 |

## Sampling across the vocabulary

### before-unrestricted.jsonl

| Top-k | Method | Frequency penalty | Rounds | Median decode tok/s |
| ---: | --- | ---: | ---: | ---: |
| 64 | cdf | 0 | 3 | 241.5 |
| 64 | gumbel | 0 | 3 | 283.5 |
| 64 | gumbel | 0.07 | 3 | 283.2 |
| 257 | cdf | 0 | 3 | 222.0 |
| 257 | gumbel | 0 | 3 | 257.3 |
| 257 | gumbel | 0.07 | 3 | 257.1 |
| 1024 | cdf | 0 | 3 | 220.8 |
| 1024 | gumbel | 0 | 3 | 254.7 |
| 1024 | gumbel | 0.07 | 3 | 242.4 |
| 0 | cdf | 0 | 3 | 207.5 |
| 0 | gumbel | 0 | 3 | 240.0 |
| 0 | gumbel | 0.07 | 3 | 230.5 |

### final-unrestricted.jsonl

| Top-k | Method | Frequency penalty | Rounds | Median decode tok/s |
| ---: | --- | ---: | ---: | ---: |
| 64 | cdf | 0 | 3 | 244.0 |
| 64 | gumbel | 0 | 3 | 286.4 |
| 64 | gumbel | 0.07 | 3 | 286.1 |
| 257 | cdf | 0 | 3 | 232.5 |
| 257 | gumbel | 0 | 3 | 271.0 |
| 257 | gumbel | 0.07 | 3 | 270.3 |
| 1024 | cdf | 0 | 3 | 232.2 |
| 1024 | gumbel | 0 | 3 | 267.6 |
| 1024 | gumbel | 0.07 | 3 | 267.7 |
| 0 | cdf | 0 | 3 | 225.2 |
| 0 | gumbel | 0 | 3 | 261.8 |
| 0 | gumbel | 0.07 | 3 | 260.4 |

## Small requests arriving during a long read

### queued-arrival.jsonl

| Median first text | Median longest gap | Median total | Document time | Priority steps |
| ---: | ---: | ---: | ---: | ---: |
| 471.36 ms | 453.91 ms | 1251.85 ms | 59.60 s | 0 |

### final-arrival.jsonl

| Median first text | Median longest gap | Median total | Document time | Priority steps |
| ---: | ---: | ---: | ---: | ---: |
| 64.06 ms | 22.09 ms | 288.53 ms | 58.81 s | 94 |

### queued-arrival-large.jsonl

| Median first text | Median longest gap | Median total | Document time | Priority steps |
| ---: | ---: | ---: | ---: | ---: |
| 2139.03 ms | 55.27 ms | 2545.23 ms | 66.29 s | 0 |

### final-arrival-large.jsonl

| Median first text | Median longest gap | Median total | Document time | Priority steps |
| ---: | ---: | ---: | ---: | ---: |
| 882.87 ms | 36.37 ms | 1117.54 ms | 65.58 s | 94 |

## Structured repetitions

### final-repetition.jsonl

| Case | Tokens | Off | On | Auto |
| --- | ---: | ---: | ---: | ---: |
| numbered | 512 | 66.1 | 771.4 | 2579.8 |
| table | 512 | 66.1 | 765.1 | 2739.4 |
| edit | 512 | 66.1 | 797.1 | 2022.8 |
| source | 1536 | 65.9 | 421.5 | 487.5 |

## Shared ledgers and active branches

### final-live-256k.jsonl

| Shared | Evaluated | Last first text | Wall time | Physical target KV |
| --- | ---: | ---: | ---: | ---: |
| No | 1,046,429 | 229.44 s | 232.29 s | 4,784 MiB |
| Yes | 261,713 | 56.66 s | 60.66 s | 1,976 MiB |

### final-shared-256k.jsonl

| Clients | Phase | Rounds | Aggregate tok/s | First text p50 | Slowest first text | Prompt reuse | Min free VRAM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | origin | 1 | 6.6 | 56453.56 ms | 56453.56 ms | 0.00% | 6,506 MiB |
| 3 | fork | 1 | 301.9 | 202.93 ms | 207.20 ms | 99.99% | 4,278 MiB |
| 4 | repeat | 3 | 376.9 | 7.64 ms | 10.97 ms | 100.00% | 4,218 MiB |
| 4 | serial | 3 | 205.1 | 3.01 ms | 3.79 ms | 100.00% | 4,218 MiB |
| 4 | edit | 2 | 285.1 | 82.47 ms | 96.64 ms | >99.99% | 4,106 MiB |
| 4 | replay | 2 | 162.8 | 3.38 ms | 4.53 ms | 100.00% | 4,104 MiB |

### final-live-1m.jsonl

| Shared | Evaluated | Last first text | Wall time | Physical target KV |
| --- | ---: | ---: | ---: | ---: |
| Yes | 1,048,073 | 404.35 s | 411.86 s | 5,096 MiB |

### final-shared-1m.jsonl

| Clients | Phase | Rounds | Aggregate tok/s | First text p50 | Slowest first text | Prompt reuse | Min free VRAM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | origin | 1 | 0.9 | 403276.57 ms | 403276.57 ms | 0.00% | 3,374 MiB |
| 3 | fork | 1 | 165.9 | 346.18 ms | 507.41 ms | >99.99% | 1,036 MiB |
| 4 | repeat | 3 | 200.9 | 26.10 ms | 37.36 ms | 100.00% | 934 MiB |
| 4 | serial | 3 | 138.8 | 10.04 ms | 12.83 ms | 100.00% | 934 MiB |
| 4 | edit | 2 | 173.3 | 199.27 ms | 234.02 ms | >99.99% | 914 MiB |
| 4 | replay | 2 | 118.6 | 10.71 ms | 12.88 ms | 100.00% | 914 MiB |

All paired replies matched.
