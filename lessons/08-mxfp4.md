# 08 · MXFP4 · Why can a tiny change double the scale?

The [OCP Microscaling Formats specification, sections 5–6](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) pairs **32 E2M1 elements** with one **E8M0** scale for MXFP4. The element table is identical to the one in [NVFP4](07-nvfp4.md). The block boundaries and allowed scales differ.

An E8M0 scale byte b represents `2^(b−127)` for b from 0 through 254. Byte 127 represents one. Byte 0 represents 2⁻¹²⁷, and 255 denotes NaN. The format has no zero scale. This lab uses scale one for an all-zero block.

## Pick a scaling policy

There is more than one way to choose a representable scale. Here we take the smallest power of two that covers the block peak, limited to the E8M0 range. The [cuDNN MX recipe](https://docs.nvidia.com/cudnn/operations/BlockScaling/batch_invariant_mx_quantize) describes this round-up policy. We use real-number ratios in Python, so floating-point behavior at a boundary can differ from a particular kernel.

```text
exponent = ceil(log2(block_peak / 6))
scale    = 2^exponent
code     = nearest_E2M1(weight / scale)
decoded  = E2M1(code) × scale
```

The OCP example based on the largest input exponent can pick a different scale. For a peak of 7, aligning the leading exponent gives 1 and clips 7 to 6. The round-up policy picks 2 and represents a wider range with coarser spacing.

## Cross a boundary

```bash
python3 -m quantlab.formats --format mxfp4
python3 -m quantlab.formats --format mxfp4 --peak 12.01
```

| Largest value | Peak / 6 | Scale byte | Scale | Reconstructed 0.75 |
| ---: | ---: | --- | ---: | ---: |
| 12 | 2 | `0x80` | 2 | 1 |
| 12.01 | 2.00167 | `0x81` | 4 | 0 |

All 32 elements share this scale. At the second setting, 0.75 divided by 4 is 0.1875, below the first E2M1 midpoint. Under NVFP4 the small values occupy a separate 16-element block. They still share a global multiplier with the large values.

## Check the block size at the reader

One standard block takes **16 data bytes + 1 scale byte = 17 bytes**, or **4.25 bits per weight**. A row of 96 values needs three scale bytes. A loader that sees only one scale for that whole row cannot decode it using the standard three-block layout. Check the logical shape, padding and scale order before interpreting the buffer.

[Next · MXFP8](09-mxfp8.md) · [Guide](../README.md)
