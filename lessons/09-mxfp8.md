# 09 · MXFP8 · Same block, more levels

MXFP8 keeps the 32-element blocks and E8M0 scales from [MXFP4](08-mxfp4.md). Each element now has eight bits. The [OCP MX specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) defines two FP8 choices. The demo uses E4M3 by default and exposes E5M2 separately.

| Format | Largest finite magnitude | Smallest positive subnormal | Bytes for 32 values plus scale |
| --- | ---: | ---: | ---: |
| MXFP4 E2M1 | 6 | 0.5 | 17 |
| MXFP8 E4M3 | 448 | 2⁻⁹ | 33 |
| MXFP8 E5M2 | 57,344 | 2⁻¹⁶ | 33 |

The extra exponent bit in E5M2 extends the range. The extra fraction bit in E4M3 can reduce error between nearby values. The reference restricts inputs to finite numbers and saturates at the largest finite level.

## Follow one element

```bash
python3 -m quantlab.formats --format mxfp8
python3 -m quantlab.formats --format mxfp8 --peak 15
python3 -m quantlab.formats --format mxfp8-e5m2 --peak 15
```

At a peak of 12, round `12 / 448` up to the next power of two. The result is 1/32, stored as `0x7a` (122 − 127 = −5). The first value, 0.125, normalizes to 4. E4M3 encodes 4 as `0x48`. Decoding gives `4 × 1/32 = 0.125`. Every number in this particular vector lands on the grid.

At a peak of 15, E4M3 can still represent 15 exactly after scaling. E5M2 rounds it to 16. Both vectors occupy **33 bytes**. That is 8.25 bits per value, excluding physical alignment.

## Check what a runtime means by FP8

The [Qwen 27B comparison](../cases/qwen-27b/README.md) includes an FP8 checkpoint with E4M3 weights and 128 × 128 BF16 scales. MXFP8 instead uses 32-element blocks with E8M0 scales. Dynamic per-token FP8 activation scaling also differs from the MXFP8 layout. Check the scale dtype and block axis whenever a runtime simply says “FP8”.

The block axis also matters. Transposing encoded bytes moves values out of their original groups. To form a block-scaled transpose, regroup and quantize from the high-precision source. [NVIDIA Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/mxfp8/mxfp8.html) describes how it prepares both orientations.

[Next · Quantization-aware distillation](10-qad.md) · [Guide](../README.md)
