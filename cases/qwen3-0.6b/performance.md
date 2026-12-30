# One INT4 file, two very different inference paths

**At a 512-token prompt, keeping V6 packed reduced peak allocation from 1,232.5 MiB to 619.1 MiB. Prefill rose from 14.17 ms to 23.06 ms.** Both measurements use the same Qwen3-0.6B checkpoint and one RTX 5880 Ada. What changed?

![Two bars compare whole-model wall time and peak allocation. A separate heatmap shows packed projections winning at one input row and losing at 512 rows.](inference.svg)

[Rebuild the files](README.md#rebuild-the-models) · [Raw trials](performance/timing.csv) · [Execution settings](performance/manifest.json) · [Benchmark code](../../quantlab/qwen3/perf.py)

```bash
# Replay the checked-in timing and profiler records on a CPU.
python3 -m quantlab.qwen3 performance
python3 -m quantlab.qwen3.dispatch
python3 -m quantlab.qwen3.chart
```

## Start with two controls

- **V0 versus V6** keeps the dense BF16 execution path and shapes fixed. V6 expands its four-bit weights **before** timing. This pair shows how much timings can differ even with the same operator shapes.
- **V6 versus V8** keeps the package and input IDs fixed. V8 repacks V6 once and executes 196 weight-only INT4 projections. The activations, attention and tied output head stay in BF16. Compare these two to study execution.

V1–V5 also materialize BF16 matrices. Their smaller files establish storage savings. This lab makes no INT8 or AWQ speed claims. The [quality experiment](README.md#results-on-the-same-298493-targets) uses the full test split and scores every path. The timing run uses a short fixed prefix to control the workload.

## Measure a request in two parts

Use one visible GPU, one host math thread, PyTorch 2.6.0+cu124 and [Transformers 4.51.3](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py), batch one, eager execution and SDPA. The benchmark verifies the registered test stream and weight hashes against the quality run.

1. **Prefill** starts with an empty dynamic KV cache. Process the first 128 or 512 test tokens and compute logits for the last position only.
2. **Decode** starts with that populated cache and processes the next 32 ground-truth IDs, one call at a time. Force the same continuation even if the model predicts another token. Check the final cache length. The decode row reports the total time of these 32 calls, excluding prefill.
3. **Repeat** three warmup pairs and seven recorded pairs per context. Start a fresh cache every time. Run all six orders of V0, V6 and V8. Alternate which context comes first by block. Keep the first recorded sample and all subsequent samples.

Wall time includes Python dispatch and synchronization. GPU events span the stream between markers, including gaps while the host submits work. They do not measure a sum of busy kernel times. Tokenization, loading, initial weight conversion, sampling and network traffic are outside both intervals. These numbers describe forced inference, without serving queues or request batching.

| Input | Path | Wall ms | Event ms | Tokens/s | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| prefill @ 128 | V0 | 14.43 | 14.42 | 8868.3 | 1162.9 |
| prefill @ 128 | V6 | 14.19 | 14.18 | 9019.6 | 1163.9 |
| prefill @ 128 | V8 | 13.90 | 13.88 | 9211.3 | 551.5 |
| decode @ 128 | V0 | 438.14 | 438.12 | 73.0 | 1163.9 |
| decode @ 128 | V6 | 421.49 | 421.47 | 75.9 | 1164.9 |
| decode @ 128 | V8 | 437.66 | 437.64 | 73.1 | 552.5 |
| prefill @ 512 | V0 | 14.12 | 14.11 | 36248.9 | 1230.5 |
| prefill @ 512 | V6 | 14.17 | 14.16 | 36123.3 | 1232.5 |
| prefill @ 512 | V8 | 23.06 | 23.04 | 22206.3 | 619.1 |
| decode @ 512 | V0 | 431.86 | 431.84 | 74.1 | 1238.3 |
| decode @ 512 | V6 | 418.69 | 418.67 | 76.4 | 1238.3 |
| decode @ 512 | V8 | 435.60 | 435.58 | 73.5 | 623.5 |

Each latency is the median of the six block medians. Divide the task's token count by that wall time for tokens/s. For example, V8 at 512 takes `435.60 / 32 ≈ 13.61 ms` per cached call. Peak memory is the maximum of the measured phase peaks. It is **PyTorch allocated device memory**, including the model, live cache and temporaries. It excludes unused allocator reservations, the CUDA context and the separate load and packing phases.

### Compute the ratio before summarizing

For every block, divide the reference median wall time by the V8 median for the same task. Report the median and range of these six ratios. A value above 1 favors V8. The median of the six ratios need not equal the ratio of the two displayed medians.

| Input | Reference | V8 speedup | Block range | V8 faster |
| --- | --- | ---: | ---: | ---: |
| prefill @ 128 | V0 | 1.021× | 0.996–1.048 | 5/6 |
| prefill @ 128 | V6 | 1.020× | 1.002–1.037 | 6/6 |
| decode @ 128 | V0 | 0.991× | 0.953–1.010 | 3/6 |
| decode @ 128 | V6 | 0.963× | 0.913–0.975 | 0/6 |
| prefill @ 512 | V0 | 0.612× | 0.587–0.633 | 0/6 |
| prefill @ 512 | V6 | 0.609× | 0.591–0.624 | 0/6 |
| decode @ 512 | V0 | 0.990× | 0.680–1.037 | 2/6 |
| decode @ 512 | V6 | 0.970× | 0.615–0.994 | 0/6 |

At 512 tokens V8 lost every prefill comparison. At 128 the gap was small. The decode comparison with V0 changed sign across blocks. One long V8 trial group also widened the 512-token decode range. Keep it in the data. Six blocks on one GPU are descriptive observations, with no confidence or portability guarantee.

### What stays resident?

A V6 file occupies 549,867,745 bytes. After expansion its parameters and rotary buffer occupy 1,192,100,096 bytes, exactly as in V0. In V8 the resident tensors are **545,259,776 bytes**.

| Resident V8 component | Bytes |
| --- | ---: |
| Unchanged BF16 parameters | 311,296,000 |
| Packed tiles | 220,200,960 |
| BF16 scales and zero offsets | 13,762,560 |
| Rotary buffer | 256 |

Neither the tokenizer on disk nor reusing a freed allocation determines live tensor storage. The cache grows independently of the four-bit weights. Here the 28 layers, 8 KV heads, head dimension 128 and BF16 keys and values require `28 × 8 × 128 × 2 × 2 = 114,688` logical bytes per cached token at batch one. Reallocating a dynamic cache can temporarily keep old and new tensors alive.

## Check what actually ran

[Separate profiler passes](performance/profile.csv) capture one prefill and **only the first cached step**. The three counts are CPU `aten::linear` calls, CPU `aten::_weight_int4pack_mm` calls and device `tinygemm_m16n8k16_chunk_kernel` launches. Each pass also contains 28 SDPA calls. The remaining V8 linear is the BF16 output head.

| Input | Path | Linear / INT4 / tinygemm | Projections µs | Head µs | SDPA µs |
| --- | --- | ---: | ---: | ---: | ---: |
| prefill @ 128 | V0 | 197 / 0 / 0 | 1808.6 | 351.7 | 140.3 |
| decode @ 128 | V0 | 197 / 0 / 0 | 1355.3 | 351.5 | 200.5 |
| prefill @ 512 | V0 | 197 / 0 / 0 | 3718.8 | 351.8 | 705.0 |
| decode @ 512 | V0 | 197 / 0 / 0 | 1416.1 | 359.4 | 219.2 |
| prefill @ 128 | V6 | 197 / 0 / 0 | 1813.0 | 353.0 | 139.7 |
| decode @ 128 | V6 | 197 / 0 / 0 | 1355.3 | 352.1 | 200.3 |
| prefill @ 512 | V6 | 197 / 0 / 0 | 3720.0 | 353.0 | 704.8 |
| decode @ 512 | V6 | 197 / 0 / 0 | 1420.5 | 357.1 | 219.7 |
| prefill @ 128 | V8 | 1 / 196 / 196 | 4624.3 | 354.5 | 133.0 |
| decode @ 128 | V8 | 1 / 196 / 196 | 612.7 | 354.7 | 186.8 |
| prefill @ 512 | V8 | 1 / 196 / 196 | 16420.6 | 357.4 | 648.3 |
| decode @ 512 | V8 | 1 / 196 / 196 | 624.4 | 354.6 | 203.6 |

Durations are sums of device time attributed by the profiler to those operator groups. They can overlap and incur profiling overhead. They cannot be subtracted from the wall-time table to calculate CPU overhead.

For the 512-token prefill, projection time went from roughly 3.72 ms to 16.42 ms. On the first cached step the direction reversed, from 1.42 ms to 0.62 ms. The unchanged output head still took roughly 0.35 ms. A smaller part of the model can become faster while the entire loop stays flat. Two further controls help explain why.

## Control 1 · Move one row across a tile boundary

Isolate five distinct layer-0 weight shapes. Q is 2,048 × 1,024, K and V are 1,024 × 1,024, O is 1,024 × 2,048, gate and up are 3,072 × 1,024, and down is 1,024 × 3,072. These dimensions are outputs × inputs. K and gate represent their respective shape pairs.

Let `M` be the number of activation rows entering the linear layer. Use matching V6 weights and identical synthetic BF16 inputs with seed 0. Compare each path to FP32 multiplication of those same decoded V6 weights and inputs. The largest observed relative L2 error was 0.001736 against a prespecified 0.015 limit. This check tests execution fidelity and says nothing about the original BF16 checkpoint's quality.

After five warmup calls per path, capture 32 identical calls per CUDA Graph. Replay eight timed batches per path, alternating the order. The [1,120 records](performance/micro.csv) contain event durations for each batch. Each cell is the median V6 time divided by the median V8 time. Hot, repeated projections omit the surrounding model and can reuse cached weights.

| M | Q | K or V shape | O | Gate or up shape | Down |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.50× | 1.08× | 1.44× | 1.76× | 1.67× |
| 2 | 1.87× | 2.01× | 2.46× | 1.87× | 1.22× |
| 4 | 1.87× | 1.96× | 2.37× | 1.82× | 1.21× |
| 8 | 1.44× | 1.51× | 2.26× | 1.43× | 1.88× |
| 15 | 1.27× | 1.50× | 1.52× | 1.14× | 1.64× |
| 16 | 1.23× | 1.48× | 1.54× | 1.11× | 1.46× |
| 17 | 1.04× | 1.32× | 0.92× | 0.94× | 0.86× |
| 31 | 0.76× | 0.90× | 0.66× | 0.69× | 0.46× |
| 32 | 0.74× | 0.88× | 0.64× | 0.83× | 0.45× |
| 33 | 0.77× | 1.02× | 0.69× | 0.66× | 0.58× |
| 64 | 0.53× | 0.69× | 0.46× | 0.46× | 0.34× |
| 128 | 0.36× | 0.51× | 0.34× | 0.26× | 0.26× |
| 256 | 0.30× | 0.31× | 0.24× | 0.20× | 0.17× |
| 512 | 0.25× | 0.28× | 0.19× | 0.22× | 0.15× |

**Look at Down, 16 → 17.** Dividing a graph batch by 32 gives V6 times of 13.880 and 8.111 µs, while V8 took 9.513 and 9.476 µs. The ratio crossed 1 mostly because the dense path got faster. An independent [untimed boundary trace](dispatch/boundary.csv) of the same shapes shows the dispatch change.

| Path | M | Kernel family | Split-K reductions | CUDA launches |
| --- | ---: | --- | ---: | ---: |
| V6 | 15 | cutlass_128x2 | 0 | 1 |
| V6 | 16 | cutlass_128x2 | 0 | 1 |
| V6 | 17 | cutlass_64x1 | 1 | 2 |
| V8 | 15 | tinygemm | 0 | 1 |
| V8 | 16 | tinygemm | 0 | 1 |
| V8 | 17 | tinygemm | 0 | 1 |

The short labels identify the `16x16_128x2_tn` and `16x16_64x1_tn` variants. At 17 rows the dense path also launches `splitKreduce_kernel`. Packed execution uses the same kernel family. Its [row tile size is 16](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cuda/int4mm.cu#L1113-L1124) and its [grid includes the number of row tiles](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cuda/int4mm.cu#L961-L978). The change in grid size alone does not predict the timing. These traces identify a plausible mechanism, without establishing the cost of an individual instruction.

## Control 2 · Replay one fixed cached step

For each path, prefill once and freeze the resulting KV prefix. Predict from the same next input token each time. Rebuild the eager cache wrapper outside the timed region. Capture exactly one step on a side stream and reuse the original prefix buffers. Before each graph replay, overwrite the output buffer with NaNs. Require **every logits value** to match that path's eager reference after each timed call.

Run three warmups per mode and eight timed calls per mode in alternating order. Repeat the six model permutations. The [576 wall-time records](dispatch/step.csv) use the same median-of-block-medians rule.

| Prefix | Path | Eager ms | Graph ms |
| ---: | --- | ---: | ---: |
| 128 | V0 | 13.297 | 3.749 |
| 128 | V6 | 12.899 | 3.743 |
| 128 | V8 | 14.270 | 2.910 |
| 512 | V0 | 13.071 | 4.088 |
| 512 | V6 | 13.432 | 4.060 |
| 512 | V8 | 13.544 | 3.281 |

Graph replay substantially reduced the time of one fixed step for all three paths. With a 128-token prefix, packed execution went from slower than expanded V6 in eager mode to faster under replay. This is consistent with launch and dispatch costs masking projection savings. Graphs also change scheduling and memory reuse, so the experiment does not isolate Python time alone.

**This control repeatedly computes the same step.** No growing cache, token selection or graph recapture is timed. Do not multiply its reciprocal by a request count or quote it as a generation rate. For sustained forced decoding use the first table. For deployment, repeat the workload with the intended engine, batch sizes, prompt lengths and cache policy.

[Reproduce the controls](README.md#rebuild-the-models) · [Graph and boundary code](../../quantlab/qwen3/dispatch.py) · [Compare equivalent-size GGUF files](../gguf/pair/README.md)
