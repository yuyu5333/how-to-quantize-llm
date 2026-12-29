# 09 · FP8 and MXFP8 · What does the extra byte buy?

## Plain FP8

This example stores each [FP8 element](https://arxiv.org/abs/2209.05433) directly. With E4M3 or E5M2, 32 values occupy **32 bytes**. There is no shared scale or block padding. The default comparison uses E4M3 for both FP8 and MXFP8.

```bash
python3 -m quantlab.formats --format fp8
python3 -m quantlab.formats --format fp8-e5m2
```

In E4M3, the first value, 0.125, is stored as `0x20`. A value of 512 exceeds the largest finite magnitude of 448 and saturates in this example. MXFP8 can represent 512 exactly with an E4M3 code for 256 and a shared scale of 2.

## Scaled FP8

FP8 specifies how a value is encoded. The scaling rule specifies which values share a multiplier. With an E4M3 code `q` and a stored dequantization scale `s`, reconstruct a value as `decode(q) × s`. In a per-tensor scheme, one scale serves every element. In [blockwise FP8](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_blockwise_scaling/fp8_blockwise_scaling.html), the block location selects a scale.

Consider a 256 × 256 matrix. All the following examples store 65,536 E4M3 bytes. To isolate the effect of block shape, use FP32 scales in the first three layouts.

| Layout | Scale count | Scale bytes | Total bytes |
| --- | ---: | ---: | ---: |
| FP8 per tensor | 1 | 4 | 65,540 |
| FP8, 1 × 128 blocks | 256 × 2 = 512 | 2,048 | 67,584 |
| FP8, 128 × 128 tiles | 2 × 2 = 4 | 16 | 65,552 |
| MXFP8, 1 × 32 blocks | 256 × 8 = 2,048 | 2,048 | 67,584 |

The left and right halves of the matrix can have very different peaks. A single per-tensor scale must accommodate both. A 2D tile scale localizes that decision to 128 rows and 128 columns. A 1D scale localizes it further to one row segment. If the exporter stores BF16 scales instead, four tile scales take eight bytes and the total becomes 65,544. Check the actual tensor dtype before carrying a storage estimate between checkpoints.

Run `python3 -m quantlab.storage` to compare these layouts with [BF16 and integer weights](../README.md#compare-quantization-formats). A 1 × 32 example cannot fill the larger blocks. The calculator marks those entries with a dash because padding depends on the backend.

## MXFP8

MXFP8 keeps the 32-element blocks and E8M0 scales from [MXFP4](08-mxfp4.md). Each element now has eight bits. The [OCP MX specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) defines two FP8 choices. The demo uses E4M3 by default and exposes E5M2 separately.

| Format | Element maximum | Smallest positive element | Bytes for 32 values |
| --- | ---: | ---: | ---: |
| MXFP4 E2M1 | 6 | 0.5 | 17 |
| FP8 E4M3 | 448 | 2⁻⁹ | 32 |
| FP8 E5M2 | 57,344 | 2⁻¹⁶ | 32 |
| MXFP8 E4M3 | 448 | 2⁻⁹ | 33 |
| MXFP8 E5M2 | 57,344 | 2⁻¹⁶ | 33 |

The extra exponent bit in E5M2 extends the range. The extra fraction bit in E4M3 can reduce error between nearby values. The reference restricts inputs to finite numbers and saturates at the largest finite level.

## Follow one element

```bash
python3 -m quantlab.formats --format mxfp8
python3 -m quantlab.formats --format mxfp8 --peak 15
python3 -m quantlab.formats --format mxfp8-e5m2 --peak 15
```

With this lab's scale policy and a peak of 12, round `12 / 448` up to the next power of two. The result is 1/32, stored as `0x7a` (122 − 127 = −5). The first value, 0.125, normalizes to 4. E4M3 encodes 4 as `0x48`. Decoding gives `4 × 1/32 = 0.125`. Every number in this particular vector lands on the grid.

At a peak of 15, E4M3 can still represent 15 exactly after scaling. E5M2 rounds it to 16. Both vectors occupy **33 bytes**. That is 8.25 bits per value, excluding physical alignment.

## Check what a runtime means by FP8

The [Qwen 27B comparison](../cases/qwen-27b/README.md) includes an FP8 checkpoint with E4M3 weights and 128 × 128 BF16 scales. MXFP8 instead uses 32-element blocks with E8M0 scales. Dynamic per-token FP8 activation scaling also differs from the MXFP8 layout. Check the scale dtype and block axis whenever a runtime simply says “FP8”.

The block axis also matters. Transposing encoded bytes moves values out of their original groups. To form a block-scaled transpose, regroup and quantize from the high-precision source. [NVIDIA Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/mxfp8/mxfp8.html) describes how it prepares both orientations.

[Next · Quantization-aware distillation](10-qad.md) · [Guide](../README.md)
