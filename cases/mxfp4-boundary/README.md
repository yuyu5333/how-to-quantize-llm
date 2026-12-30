# MXFP4 on H20 · How can one scale byte change 26 codes?

The first weight in a synthetic block is **0.15625**. The largest magnitude in that block is **0.75**. Is a scale of 0.125 large enough?

Yes. The largest E2M1 magnitude is 6, and `6 × 0.125 = 0.75`. A scale of 0.25 would cover it too, but it would move all 32 weights onto a coarser grid. The [round-up policy in lesson 08](../../lessons/08-mxfp4.md#cross-a-boundary) chooses the smallest scale that covers the peak. MXFP4 also permits other conversion policies.

## Reproduce the effect on a CPU

From the repository root, run this with Python 3.9 or newer. No weights, network or GPU are required.

```bash
python3 -m quantlab.mxfp4_boundary
```

The [experiment](../../quantlab/mxfp4_boundary.py) uses the [same generator](../../quantlab/cases/common.py) as the [two-tile study](../deepseek-v4-flash/README.md). Seed 11 produces a 128 × 128 weight matrix and seed 13 produces eight input vectors. Only the expert matrix enters this comparison.

First, check the reference scale for each of the 512 blocks. Then deliberately increase the scale byte of **block 287** from 124 to 125 and re-encode its 32 values. This controlled change reproduces the effect even on machines where the two scale calculations agree.

| Run | Scale bytes changed | Packed bytes changed | Element codes changed | Relative output error |
| --- | ---: | ---: | ---: | ---: |
| Reference | 0 | 0 | 0 | 15.95559% |
| Force the next scale in block 287 | 1 | 15 | 26 | 15.99234% |

Both payloads occupy **8,704 bytes** each, with 8,192 bytes of packed codes and 512 bytes of scales. Two element codes share each packed byte. The error is `100 × ‖X Ŵᵀ − X Wᵀ‖F / ‖X Wᵀ‖F`, pooled over all 1,024 outputs. The reference row already includes quantization error.

## Trace the first changed code

All indices start at zero. Block 287 begins at flattened index `287 × 32 = 9,184`, or row 71, column 96. The generator gives that position a weight of 0.15625.

| E8M0 byte | Scale | Normalized weight | E2M1 value | Code | Decoded weight |
| ---: | ---: | ---: | ---: | --- | ---: |
| 124 | 0.125 | 1.25 | 1 | `0010` | 0.125 |
| 125 | 0.25 | 0.625 | 0.5 | `0001` | 0.125 |

**The first code changes, yet its decoded weight stays the same.** At 1.25 the tie breaks toward the even code for 1. At 0.625 the nearer level is 0.5. The next weight, 0.1796875, decodes to 0.1875 and 0.125 respectively. Count changed codes separately from changed numerical values.

## What the H20 experiment showed

An earlier check used PyTorch 2.4.0 with CUDA 12.4 and FP64 arithmetic on synthetic data. On one H20, we tried the same conversion policy with two ways of selecting its scale. The expression `ceil(log2(A / 6))` selects the scale exponent in exact arithmetic for a positive peak A in the ordinary range. A second implementation compares A directly with the finite endpoints `6 × 2^e`, keeping equality on the smaller scale.

| Single change from the original CUDA path | Scale bytes differing from CPU | Packed bytes differing from CPU |
| --- | ---: | ---: |
| Original log-based selection | 1 | 15 |
| Compare the peak with range endpoints | 0 | 0 |
| Only look up the decoded scale | 1 | 15 |
| Only change how midpoint ties are implemented | 1 | 15 |

The mismatch was isolated to scale selection. The original run did not record all intermediate values, so it cannot identify the specific instruction responsible. Reconstructing the synthetic block gives an exact boundary at 0.75. The observations apply to this input and software stack.

The final implementation used endpoint comparisons, exact scale lookup and explicit midpoint comparisons. It matched the reference codes, scales and reconstructed weights on eight H20 GPUs tested individually with the same inputs. Projections used FP64 after decoding. These checks measure numerical agreement. They do not measure model accuracy, native FP4 throughput or multi-GPU scaling.

## Why one last bit can double the scale

A separate FP64 run of the optional probe below (PyTorch 2.14.1, CUDA 13.0) captured the intermediate values for block 287. The CPU and CUDA paths used the same input tensor values.

| Operation | PyTorch on CPU | PyTorch on CUDA |
| --- | ---: | ---: |
| Peak divided by 6 | 0.125 | 0.125 |
| Base-two logarithm | −3 | −2.9999999999999996 |
| Ceiling of that result | −3 | −2 |
| Selected scale | 0.125 | 0.25 |

The exact logarithm is −3. The observed CUDA result was just above that integer. Taking the ceiling amplified the small difference into a full exponent step. The endpoint comparison kept the scale at 0.125 on both paths. These intermediate values explain this second run. The earlier H20 check only established which stage differed.

## Probe your own implementation

If PyTorch is already installed, run `python3 -m quantlab.mxfp4_boundary --device cpu`. With a CUDA-enabled build and an available GPU, try `python3 -m quantlab.mxfp4_boundary --device cuda` on a single device.

The optional probe runs only the two scale selectors in PyTorch. It prints the peak, ratio, logarithm and selected bytes for block 287 and any mismatched blocks. The Python encoder handles packing, element rounding and output error for both selectors. A result of **0 / 0 / 0** for the local log-based probe is valid. The forced-scale row is a separate control and always changes one block.

[Back to the format comparison](../../README.md#compare-quantization-formats) · [Read the scale rules](../../lessons/08-mxfp4.md)
