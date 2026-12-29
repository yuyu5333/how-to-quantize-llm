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

The last 16 inputs repeat `[-0.5, 1.0, 3.0, peak]` four times. The `--peak` argument sets the last number in each copy. The lab then computes the scale from all 32 inputs. These two runs change four values and leave the other 28 untouched.

```bash
# 6 is the largest E2M1 value. A scale of 2 covers exactly 12.
python3 -m quantlab.formats --format mxfp4 --peak 12.00

# 12.01 exceeds that limit. The next allowed scale is 4.
python3 -m quantlab.formats --format mxfp4 --peak 12.01
```

| Input peak | Peak / 6 | Scale byte | Steps | Decoded 0.75 | Decoded 1.0 |
| ---: | ---: | --- | --- | ---: | ---: |
| 12.00 | 2 | `0x80` | `[2.0]` | 1.0 | 1.0 |
| 12.01 | 2.00167 | `0x81` | `[4.0]` | 0.0 | 0.0 |

**Follow the unchanged weight 1.0.** Find it in the second position of the second input list. The same position in `Reconstructed quartets` shows the decoded weight.

- With scale 2, divide 1.0 by 2 to get 0.5. E2M1 stores 0.5 exactly. Multiplying by 2 gives 1.0.
- With scale 4, divide 1.0 by 4 to get 0.25. It is halfway between 0 and 0.5. The lab breaks ties toward the even code, so it picks 0. Multiplying by 4 still gives 0.

The input 0.75 also rounds to zero in the second run because 0.75 / 4 falls below that midpoint. Under NVFP4 the first 16 values occupy a separate block, although both blocks still share a global multiplier.

## Check the block size at the reader

One standard block takes **16 data bytes + 1 scale byte = 17 bytes**, or **4.25 bits per weight**. A row of 96 values needs three scale bytes. A loader that sees only one scale for that whole row cannot decode it using the standard three-block layout. Check the logical shape, padding and scale order before interpreting the buffer.

[Next · MXFP8](09-mxfp8.md) · [Guide](../README.md)
