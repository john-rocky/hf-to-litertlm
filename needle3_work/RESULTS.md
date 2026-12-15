# Needle 3 CPU results

On 2026-12-15 the Linux x86-64 host ran LiteRT-LM 0.18.0 with three CPU threads
on an Intel Xeon Platinum 8488C. All three shipped bundles returned the
expected tool name and arguments for every prompt. Float32 reproduced all
512 greedy tokens. Int8 changed the wording before the order lookup, and
int4 changed it before the flight, order and email calls.

| Recipe | Bytes | First top 1 | First top 5 overlap | Same tokens | Exact through EOS | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| float32 | 485,003,880 | 8/8 | 40/40 | 512/512 | 8/8 | 776.2 | 116.0 |
| int8 | 132,115,152 | 8/8 | 40/40 | 460/512 | 7/8 | 1073.4 | 273.8 |
| int4 | 81,700,736 | 8/8 | 31/40 | 292/512 | 5/8 | 1002.9 | 330.6 |

## Per prompt against Cactus JAX float32

Each cell gives **maximum absolute first-step logit error / top-five set
overlap out of 5 / equal token positions out of 64 / common prefix length**.
Top one agreed in all 24 comparisons. EOS is the reference step counting
from one. Decoding past EOS measures drift and the trailing tokens are
excluded from the JSON checks.

| Prompt | EOS | float32 | int8 | int4 |
|---|---:|---|---|---|
| What's the weather in Lagos? | 45 | 7.2479e-05 / 5 / 64 / 64 | 0.23176 / 5 / 64 / 64 | 1.4586 / 4 / 48 / 46 |
| Is it raining in Tokyo? | 47 | 6.8665e-05 / 5 / 64 / 64 | 0.299 / 5 / 64 / 64 | 1.2695 / 4 / 61 / 61 |
| Translate hello to Spanish. | 43 | 8.7738e-05 / 5 / 64 / 64 | 0.17916 / 5 / 44 / 44 | 2.2534 / 4 / 44 / 44 |
| Set an alarm for 07:30. | 37 | 7.6294e-05 / 5 / 64 / 64 | 0.15842 / 5 / 39 / 39 | 1.2199 / 3 / 39 / 39 |
| Find flights from Paris to Berlin. | 51 | 8.7738e-05 / 5 / 64 / 64 | 0.18848 / 5 / 64 / 64 | 2.1656 / 4 / 21 / 21 |
| Play Blue Moon. | 43 | 6.8665e-05 / 5 / 64 / 64 | 0.34859 / 5 / 64 / 64 | 1.9264 / 4 / 49 / 49 |
| Look up order ABC123. | 45 | 5.3406e-05 / 5 / 64 / 64 | 0.50919 / 5 / 57 / 13 | 1.6256 / 3 / 23 / 13 |
| Email Sam to say good morning. | 48 | 6.1035e-05 / 5 / 64 / 64 | 1.0443 / 5 / 64 / 64 | 1.932 / 5 / 7 / 2 |

The reference is the Cactus implementation at
`f16bf49d96925a636cfc296c6512a4cc7f08836f` with the safetensors file at
`c95d25b4efa1e9601e785d92438e4ade0dbddbf8`. A debugger read all 8,192
logits at each LiteRT-LM CPU sampling step with top-k 1 and temperature 0.
For 64 steps a temporary copy changed one metadata byte, replacing EOS as
the stop token with padding. All logits up to and including the original
stop matched the unmodified bundle exactly. Timing used a separate run
without the debugger, one warmup and three rounds of eight fresh sessions
on the same engine. Rates are medians across the eight per-prompt medians
from the runtime's benchmark counters. Host load can vary.

## Comparison with saved Cactus compute settings

Using the checkpoint's bfloat16 compute setting and original FP16
parameters also gave the same first token in every case. The columns below
give **maximum absolute first-step error / top-five overlap / equal token
positions out of 64** against this second reference.

| Prompt | float32 | int8 | int4 |
|---|---|---|---|
| What's the weather in Lagos? | 0.76271 / 5 / 64 | 0.98764 / 5 / 64 | 2.2164 / 4 / 48 |
| Is it raining in Tokyo? | 0.73951 / 5 / 64 | 0.53815 / 5 / 64 | 2.0048 / 4 / 61 |
| Translate hello to Spanish. | 0.17112 / 4 / 47 | 0.22172 / 4 / 45 | 2.3037 / 4 / 45 |
| Set an alarm for 07:30. | 0.39854 / 5 / 40 | 0.51546 / 5 / 44 | 1.6036 / 3 / 41 |
| Find flights from Paris to Berlin. | 0.93415 / 5 / 55 | 1.1097 / 5 / 55 | 1.2589 / 4 / 21 |
| Play Blue Moon. | 0.81684 / 5 / 64 | 0.55832 / 5 / 64 | 1.2019 / 4 / 49 |
| Look up order ABC123. | 0.16135 / 5 / 16 | 0.58817 / 5 / 21 | 1.5436 / 3 / 44 |
| Email Sam to say good morning. | 0.19215 / 5 / 64 | 0.85855 / 5 / 64 | 1.7442 / 5 / 7 |

## WebGPU on Linux

The only adapter selected was Mesa llvmpipe (LLVM 20.1.2, Vulkan software).
All recipes refused non-constant batched matrix multiplication
(`BATCH_MATMUL`), `BITWISE_XOR` and `LOG_SOFTMAX`. Int4 also refused
`GATHER` with multidimensional indices. The delegate reported 238 of 4,929
operations for float32, 241 of 4,947 for int8 and 138 of 4,971 for int4.
The float32 and int4 engines required full delegation and failed creation.
The int8 process exited on SIGSEGV after reporting unsupported operations.
No GPU rate or hardware GPU compatibility is claimed.

## Bundle SHA-256

```text
f5336d561912088d6a14ba418fc2d247d9fa3ebe302816510f4ea284403e2622  needle3_float32.litertlm
43c2e7c447d056b305da1602b4214354c6462bf20597c203fcde030ff28d3668  needle3_int8.litertlm
fd18ec6f43f80fd6e852dacf8d2e8ba787976bd04e76c73ee83c4558eb65596f  needle3_int4.litertlm
```
