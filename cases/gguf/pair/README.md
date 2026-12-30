# Same bytes, different kernels · Q4_0 and pure Q4_K

Both synthetic GGUFs occupy **1,835,136 bytes**. F16 embeddings, F32 norms and the same 29 quantized matrices make this a useful control. Does the lower KL file also run faster?

```bash
# From the repository root. Both commands work offline.
python3 -m quantlab.gguf --compare Q4_0 Q4_K
python3 -m quantlab.gguf_pair
```

The first command reads the [original 19-file sweep](../README.md). The second uses a **new paired run**. The two runs have different timings. The CPU reload check precedes timing and compares the same 186 held-out positions against F16. Recorded mean KL was 0.027102 nats for Q4_0 and 0.018326 for pure Q4_K. This tiny, untrained model measures numerical drift on synthetic inputs. It cannot measure language quality.

## Change the order before declaring a winner

Use one RTX 5880 Ada, llama.cpp b7999, CUDA 12.4, five offloaded layers, one CPU thread, F16 K/V, no flash attention and a 256-token context. The driver checks the effective batch and microbatch limits of 128 for prompt processing and 64 for generation. Generation processes one token per step. See the [protocol and GGUF fingerprints](manifest.json).

Run six blocks. On even blocks start with default warmup and run Q4_0 before Q4_K. On odd blocks start with warmup disabled and reverse the file order. Each file and warmup combination gets its own `llama-bench` invocation, always with `pp128` followed by `tg64`. All [336 durations](timing.csv) are kept.

Reduce seven durations to their median for each task in one invocation. Divide the token count by the median of the six block medians to get rates. Divide Q4_0 duration by Q4_K duration **within each block** to get Q4_K speedup. The range spans the six ratios.

| Warmup | Task | Q4_0 tok/s | Q4_K tok/s | Q4_K speedup | Range | Q4_K faster |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| default | pp128 | 170,380.7 | 173,706.8 | 1.020× | 0.988–1.028 | 5/6 |
| default | tg64 | 5,677.1 | 5,574.9 | 0.981× | 0.966–0.992 | 0/6 |
| off | pp128 | 169,940.2 | 170,458.7 | 1.006× | 0.989–1.101 | 4/6 |
| off | tg64 | 5,677.8 | 5,564.8 | 0.982× | 0.973–1.008 | 1/6 |

Q4_K lost all six generation comparisons under default warmup. Prompt processing favored Q4_K in five of six blocks. The effect is small on this workload. These observations do not establish a general ordering between the two formats.

## Why keep the first trial?

For each invocation, compute `first duration / median(next six durations) − 1`. The table reports the median excess across blocks and counts how often the first duration was strictly larger than all six later ones. It does not change the main estimator.

| Warmup | Task | File | First vs next six | First strictly slowest |
| --- | --- | --- | ---: | ---: |
| default | pp128 | Q4_0 | +16.13% | 6/6 |
| default | pp128 | Q4_K | +15.31% | 6/6 |
| default | tg64 | Q4_0 | +1.07% | 5/6 |
| default | tg64 | Q4_K | +0.75% | 4/6 |
| off | pp128 | Q4_0 | +10776.37% | 6/6 |
| off | pp128 | Q4_K | +10954.95% | 6/6 |
| off | tg64 | Q4_0 | +72.88% | 6/6 |
| off | tg64 | Q4_K | +71.29% | 6/6 |

In the [pinned code](https://github.com/ggml-org/llama.cpp/blob/0c1f39a9ae68d502bc73b2901e6985ae9f4557a1/tools/llama-bench/llama-bench.cpp#L2159-L2258), default warmup runs the full 128-token prompt but only **one** generation step. Even with default warmup the first prompt sample was slowest in all 12 invocations. With warmup off it took over 100 times the median of the next six in a typical invocation. A 10,000% excess corresponds to 101 times the baseline duration.

The native tool uses pseudo-random tokens. Omitting warmup can also change where its random stream starts for recorded trials. The matched file comparisons use the same mode, binary and task order. Treat comparisons across warmup modes as diagnostics. These data cannot separate initial setup, clock changes, cache state and input differences.

## Check the selected kernels

In separate Nsight Systems runs, request one task and one repetition per process, skip warmup and trace individual CUDA Graph nodes. The [kernel ledger](kernels.csv) contains launch counts across each captured process. All profiler timings are excluded from the benchmark.

| File | Task | Type ID | MMQ | Fixup | MMVQ | All kernels |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q4_0 | pp128 | 2 | 25 | 25 | 3 | 142 |
| Q4_0 | tg64 | 2 | 0 | 0 | 1600 | 5504 |
| Q4_K | pp128 | 12 | 25 | 25 | 3 | 142 |
| Q4_K | tg64 | 12 | 0 | 0 | 1600 | 5504 |

- **MMQ** counts `mul_mat_q` launches. **Fixup** counts the separate `mul_mat_q_stream_k_fixup` reduction. Both appear during prompt processing.
- **MMVQ** counts `mul_mat_vec_q` launches. During generation, 1,600 launches over 64 steps mean 25 per step. This is a launch count, distinct from the 29 stored low-precision matrices. The workload also includes fused operations.
- The demangled templates identify [type 2 for Q4_0 and type 12 for Q4_K](https://github.com/ggml-org/llama.cpp/blob/0c1f39a9ae68d502bc73b2901e6985ae9f4557a1/ggml/include/ggml.h). Equal counts can hide different work inside those kernels. A trace of a cold process identifies the observed path. It cannot attribute the timing gap to a particular instruction.

## Collect another run

First [build the pinned CPU and CUDA binaries and generate all GGUFs](../../../toolkits/llama-cpp.md). Use a free device with Nsight Systems on `PATH` and CUDA tracing support. The recorded run used Nsight Systems 2023.4.4.54. Use the same Bash session, with the CUDA tool directory at `outputs/cuda/bin`.

```bash
# Check the original sweep before collecting the paired follow-up.
python -m quantlab.gguf --audit outputs/gguf
nsys --version
# Replace 0 with the index of a free device.
export CUDA_VISIBLE_DEVICES=0
python -m quantlab.gguf_pair outputs/pair --source outputs/gguf --bin outputs/cuda/bin
python -m quantlab.gguf_pair outputs/pair
```

Use a new destination. [The driver](../../../quantlab/gguf_pair.py) reads the original files, checks their layouts and CPU comparison records, then benchmarks temporary byte-identical copies. It keeps only two CSVs and a manifest. Trace databases, command output and machine identifiers are excluded. The offline checker verifies the protocol, hashes and record coverage. It cannot recreate missing native binary inputs.

[Back to GGUF](../README.md) · [Repeat the question on a trained Qwen model](../../qwen3-0.6b/performance.md)
