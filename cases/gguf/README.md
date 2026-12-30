# Why does a Q4_K_M file cost 4.94 bits per weight?

A **Q4_K block** stores 256 weights in 144 bytes, or **4.5 bits per weight** (bpw). The **stock Q4_K_M preset** used 4.8967 bpw for tensor data and 4.9396 bpw for the whole file in this experiment. All three numbers describe the same export at different levels.

```bash
# Standard library. Recompute storage and decode a real block from the saved run.
python3 -m quantlab.gguf
# Recompute median throughput and the range across seven trials.
python3 -m quantlab.gguf --timing
# Check all four archived files against their manifest.
python3 -m quantlab.gguf --audit
```

[Run the native conversions, reloads and GPU benchmark](../../toolkits/llama-cpp.md) · [Measured sizes and KL](runs.csv) · [Tensor types](tensors.csv) · [Raw timings](timing.csv)

## Audit a run

The [manifest](manifest.json) binds the tensor map, size and KL ledger, saved block and raw timing file to one protocol. The archived manifest was assembled from the original settings and files. The native driver writes one for each new benchmark. SHA-256 catches a changed file when the manifest is unchanged. It cannot independently authenticate the author or prove how measurements were made.

The timing reader expects each of 19 presets exactly once for prompt processing and once for generation. Row order can change. Two copies of the same task cannot stand in for a missing task even when the row count is 38. An intentional subset needs `--partial`. It still needs recognized keys, unique rows and seven positive nanosecond samples per task.

```bash
# From the repository root, retain one preset and its two tasks.
mkdir -p outputs
head -n 3 cases/gguf/timing.csv > outputs/subset.csv
python3 -m quantlab.gguf --timing outputs/subset.csv --partial
```

The summary checks the timing structure. The complete audit also checks the file hashes, run settings, layouts and saved Q4_K decode. It needs the original byte order of each file and accepts only the full sweep.

## Read the file from the outside in

GGUF is a container. GGML defines storage types such as Q4_K. A llama.cpp preset decides which type to use for each tensor. The filename alone cannot tell you the type map.

The [reader](../../quantlab/gguf.py) expects one little-endian GGUF v3 file, a supported type for every tensor and complete blocks along the fastest axis. It reads the directory without loading the weights. It rejects unknown types, overlapping or truncated data, unsupported metadata arrays and partial rows. On a shard it reports that file only.

| Component | Stock Q4_K_M bytes | How to check |
| --- | ---: | --- |
| Header, metadata, tensor directory | 15,459 | Read counts, key-value pairs, names, dimensions, types and offsets |
| Alignment before data | 29 | Round up to a multiple of 32 |
| 25 Q4_K tensors | 1,327,104 | 2,359,296 weights × 144 / 256 |
| 5 Q6_K tensors | 430,080 | 524,288 weights × 210 / 256 |
| 9 F32 norms | 9,216 | 2,304 values × 4 |
| Other gaps or trailing bytes | 0 | Compare offsets and the end of the last tensor with EOF |
| **Total** | **1,781,888** | **8 × 1,781,888 / 2,885,888 = 4.9396 bpw** |

Both bpw columns use all 2,885,888 stored scalar values, including norms. Tensor bytes include local codes and scale metadata. File bytes include everything on disk. Neither number measures runtime memory. A loader can repack a tensor, and the KV cache, workspace and allocator add their own costs.

## Decode one super-block

The [saved Q4_K block](q4k.json) comes from the first query matrix in the uniform run. Each super-block contains two FP16 multipliers, twelve bytes encoding eight pairs of six-bit scale and minimum indices, and 128 bytes of codes. These are eight groups of 32 weights.

The first code byte is `0xba`. Its low nibble gives **10** for weight 0. Where does the high nibble **11** go, weight 1 or weight 32? Start with the low nibble.

```text
d = 0.0002008676528930664     dmin = 0.0014677047729492188
scale index = 61              minimum index = 63
w[0] = d × 61 × 10 − dmin × 63 = 0.030063867568969727
```

Each pair of groups shares 32 bytes. The first group uses all 32 low nibbles. The next uses the high nibbles. So the high nibble belongs to **weight 32** and needs the second group's parameters. Reusing the first scale and minimum gives the wrong value even though the byte count is correct.

```text
w[32] = d × 58 × 11 − dmin × 61 = 0.03862357139587402
```

The replay prints both weights and checks all 256 values against the upstream decoder. The encoder must separately decide which levels, scales and minima to use.

## Compare the same 29 matrices

A four-layer, untrained Llama has 28 transformer matrices, one output head, one embedding table and nine norms. The [generator](../../quantlab/llama.py) uses PCG64 seed 1301, 256 hidden channels, 512 intermediate channels, eight heads and a 512-entry vocabulary. Matrix entries are integers from −96 through 96 divided by 1,024. They are exactly representable in both F16 and BF16.

All rows below keep the **same F16 embedding and F32 norms**. The imatrix covers all 29 eligible matrices. The lookup table has no imatrix entry. Forcing it into IQ1_S with the pure option fails in this build. The two stock comparisons below use the preset's embedding rule instead.

| Type on the 29 matrices | Values / block | B / block | Block bpw | Tensor bpw | File bpw | Mean KL (nats) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F16 | 1 | 2 | 16.0000 | 16.0128 | 16.0550 | 0.000000 |
| BF16 | 1 | 2 | 16.0000 | 16.0128 | 16.0551 | 0.000015 |
| Q8_0 | 32 | 34 | 8.5000 | 8.8594 | 8.9023 | 0.000251 |
| Q4_0 | 32 | 18 | 4.5000 | 5.0443 | 5.0872 | 0.027102 |
| Q4_1 | 32 | 20 | 5.0000 | 5.5212 | 5.5641 | 0.018320 |
| Q2_K | 256 | 84 | 2.6250 | 3.2559 | 3.2989 | 0.241033 |
| Q3_K | 256 | 110 | 3.4375 | 4.0309 | 4.0738 | 0.081308 |
| Q4_K | 256 | 144 | 4.5000 | 5.0443 | 5.0872 | 0.018326 |
| Q5_K | 256 | 176 | 5.5000 | 5.9980 | 6.0410 | 0.005338 |
| Q6_K | 256 | 210 | 6.5625 | 7.0114 | 7.0544 | 0.001550 |
| IQ1_S | 256 | 50 | 1.5625 | 2.2425 | 2.2855 | 0.555069 |
| IQ2_XXS | 256 | 66 | 2.0625 | 2.7194 | 2.7624 | 0.437708 |
| IQ3_XXS | 256 | 98 | 3.0625 | 3.6732 | 3.7161 | 0.139493 |
| IQ4_XS | 256 | 136 | 4.2500 | 4.8058 | 4.8488 | 0.026819 |

Read across **Q4_0 and Q4_K**. Both have 4.5 block bpw and take exactly 1,835,136 file bytes here. Q4_0 uses one FP16 scale per 32 values. Q4_K spends the same total on a two-level layout. Q4_1 adds an offset per block. Q8_0 uses signed byte codes. K types differ in how they pack group parameters and the high bits of codes. IQ1_S, IQ2_XXS and IQ3_XXS use vector grids. IQ4_XS uses nonlinear scalar levels. Shared tables in the runtime binary are outside the GGUF file.

**How KL was measured.** Run the pinned native tools on CPU with one thread. Calibrate on six 64-token chunks (seed 1302). Save F16 token IDs and compressed log probabilities from a different six chunks (seed 1303). Each reload scores positions 32 through 62 of each chunk, 186 predictions in all. The table reports mean KL from the saved F16 reference distribution to the candidate in natural log units. This includes kernel arithmetic and reference log-probability rounding. Even the BF16 control can have nonzero KL despite identical starting weights. A random network measures output drift only. It cannot establish language quality.

## Change one policy at a time

```bash
# List only the tensors whose storage type changes. Do all of them get wider?
python3 -m quantlab.gguf --compare Q4_K_S Q4_K_M --tensors
# If no types change, can calibration still affect file bytes or KL?
python3 -m quantlab.gguf --compare Q4_K_M-no-imatrix Q4_K_M
```

| Preset | Embedding | Imatrix supplied | Tensor bpw | File bpw | Mean KL (nats) |
| --- | --- | --- | ---: | ---: | ---: |
| Q4_K_S | F16 | Yes | 5.2288 | 5.2717 | 0.013921 |
| Q4_K_M | F16 | Yes | 5.4190 | 5.4619 | 0.016422 |
| Q4_K_M | F16 | No | 5.4190 | 5.4613 | 0.019449 |
| Q4_K_M stock | Q4_K | Yes | 4.8967 | 4.9396 | 0.020293 |
| IQ1_S stock | Q2_K | Yes | 1.9558 | 1.9988 | 0.436833 |

- **S versus M.** Six tensors change in the [type map](tensors.csv). In blocks 0 and 1 each value projection shrinks by 8,192 bytes. In blocks 2 and 3 each value projection grows by 8,704 bytes and each down projection grows by 33,792. The net change is `2 × (−8,192 + 8,704 + 33,792) = 68,608` extra bytes. Mean KL also rose on these synthetic inputs.
- **With versus without calibration.** The two controlled M rows have identical types and payload sizes. Supplying the imatrix changed the codes and added 224 file bytes of metadata and alignment. It did not embed the entire calibration file. Each encoder decides how to use importance weights.
- **Stock versus controlled.** Allowing M to change the embedding saves 188,416 bytes here. Stock IQ1_S also mixes IQ2_XXS, Q2_K and Q5_K into the model. Its file cost cannot be predicted from its 50-byte block alone.

## Does a smaller file decode faster?

We used one RTX 5880 Ada, llama.cpp b7999, CUDA 12.4, all five offloadable layers on device and one host thread. Both tasks used a 256-token context, F16 keys and values, and disabled flash attention. The effective batch and microbatch limits were 128 tokens for the prompt test and 64 for the generation test. Generation decodes one token at a time. Each column shows median tokens/s from seven timed repetitions. The [raw nanosecond samples](timing.csv) include all 19 files.

| Controlled run | File bytes | Prompt, 128 tokens | Generation, 64 tokens |
| --- | ---: | ---: | ---: |
| F16 | 5,791,616 | 217,539.1 | 6,345.8 |
| Q8_0 | 3,211,392 | 171,174.7 | 5,601.9 |
| Q4_0 | 1,835,136 | 169,034.0 | 5,663.8 |
| Q4_K | 1,835,136 | 172,220.8 | 5,553.2 |
| IQ1_S | 824,448 | 167,701.3 | 5,208.5 |

```bash
# Compare size, output drift and both timing distributions for the same pair.
python3 -m quantlab.gguf --compare Q4_0 Q4_K
```

At equal file size, Q4_K had lower KL and higher median prompt throughput, but lower median generation throughput. The seven generation measurements ranged from 4,865.5 to 5,687.7 tokens/s for Q4_0 and 4,759.0 to 5,569.5 for Q4_K. Those ranges overlap. The timing logs alone cannot establish a stable speed advantage or identify the kernel responsible.

F16 had the highest median generation rate among these rows. No sampling, networking or end-to-end request latency is measured. Repeat on your intended model, machine and context before making a deployment choice.

**Follow-up.** [Alternate the order of Q4_0 and Q4_K](pair/README.md), keep the first trial and inspect the actual matrix and vector kernels. Run `python3 -m quantlab.gguf_pair` to replay the separate measurements.

[Build and run the experiments](../../toolkits/llama-cpp.md) · [Try mixed-bit EXL2 on one projection](../../toolkits/exl2.md) · [Return to the course](../../README.md)
