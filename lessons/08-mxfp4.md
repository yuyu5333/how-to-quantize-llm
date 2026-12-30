# 08 · MXFP4 · When does the scale double?

One weight stays at 1.0 while the block peak increases from 12.00 to 12.01. Can that unchanged weight now decode to zero? **Yes, with the scale policy and rounding mode used in this lab.** A different policy can keep it at 1.0 using exactly the same storage format.

## 1. Format · What fits in a block?

The [OCP MX v1.0 specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) defines the layout in Tables 1, 5 and 7. A complete MXFP4 block has two parts.

| Stored quantity | Representation | Bytes |
| --- | --- | ---: |
| 32 elements | E2M1, four bits per element | 16 |
| One shared scale | E8M0, eight bits | 1 |
| **Logical payload** | **4.25 bits per element** | **17** |

Each E2M1 code has a sign, two exponent bits and one fraction bit. The table lists the nonnegative codes in binary. The sign bit supplies their negative counterparts.

| Code | `0000` | `0001` | `0010` | `0011` | `0100` | `0101` | `0110` | `0111` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Value | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 |

For a finite E8M0 byte `b` from 0 through 254, the shared scale is `S = 2^(b − 127)`. Byte 255 denotes NaN. E8M0 has no zero scale. To decode a weight, multiply its E2M1 value by `S`. For example, the element code `0001` means 0.5, so it decodes to 1 at scale 2 and to 2 at scale 4.

This determines how to **read** the block. When writing the block, the encoder still has to choose a scale and round each input.

## 2. Scale selection · Which range should the block cover?

Let `A` be the largest absolute input among all 32 values. One scale applies to the entire block. The largest magnitude it can represent is `6 × S`. Consider two ways to choose `S` for a positive peak within the ordinary scale range.

| Policy | Scale formula | At A = 12.00 | At A = 12.01 |
| --- | --- | ---: | ---: |
| Round up to cover the peak, used by this lab | `2^ceil(log2(A / 6))` | 2 | 4 |
| Align the leading exponent, as described in OCP §6.3 | `2^floor(log2(A)) / 4` | 2 | 2 |

**Why divide by 6 in one rule and 4 in the other?** Six is the largest E2M1 value. Four is the largest **power of two** in the E2M1 table.

- **Round up.** At 12.01, scale 2 falls just short because `6 × 2 = 12`. The next power of two is 4. This avoids clipping the peak but makes the spacing near zero coarser.
- **Align exponents.** The largest power of two at or below 12.01 is 8. Dividing by 4 gives scale 2. Small weights keep the finer spacing. With saturation, the peak clips to 12.

OCP §6.3 recommends supporting exponent alignment and allows other conversion algorithms. The [cuDNN batch-invariant MX recipe](https://docs.nvidia.com/cudnn/operations/BlockScaling/batch_invariant_mx_quantize) describes the round-up approach. Our [reference encoder](../quantlab/formats.py) uses Python arithmetic, so boundary behavior can differ from a hardware kernel. It limits the exponent to −127 through 127 and picks scale 1 for an all-zero block.

## 3. Element rounding · Which code should each weight use?

Once the scale is fixed, divide each weight by that scale. The lab rounds the result to the nearest E2M1 value. At an exact midpoint, choose the code whose **last bit is zero**. The parity refers to the encoding, even when the numerical value is fractional. Values beyond the finite endpoints saturate at −6 or +6.

OCP §§5.3.3 and 6.3 require implementations to support round-to-nearest, ties-to-even. They may also offer other rounding modes. Section 5.3.3 requires support for saturation on overflow. Both choices are explicit in this lab.

| Input weight | Scale | Weight / scale | Selected E2M1 value | Decoded weight |
| ---: | ---: | ---: | --- | ---: |
| 1.0 | 2 | 0.5 | 0.5 (`0001`), exact | 1.0 |
| 1.0 | 4 | 0.25 | 0 (`0000`), tie with 0.5 | 0.0 |
| 3.0 | 4 | 0.75 | 1 (`0010`), tie with 0.5 | 4.0 |

The two ties go in opposite directions. At 0.25, the even code is the lower neighbor. At 0.75, it is the upper neighbor. Selecting the block scale and rounding an element are separate operations.

## Cross a boundary

The last 16 inputs repeat `[-0.5, 1.0, 3.0, peak]` four times. The `--peak` argument sets the last value of each copy. These two runs change four inputs and leave the other 28 untouched.

```bash
# Round-up policy, exactly at the boundary.
python3 -m quantlab.formats --format mxfp4 --peak 12.00

# Same policy and rounding mode, just above the boundary.
python3 -m quantlab.formats --format mxfp4 --peak 12.01
```

Look for the shared scale under `Dequantization scales`. Under `Reconstructed quartets`, the third entry of the first list corresponds to 0.75. The last three entries of the second list correspond to 1.0, 3.0 and the peak.

| Input peak | Scale byte | Scale | Decoded 0.75 | Decoded 1.0 | Decoded 3.0 | Decoded peak |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 12.00 | `0x80` | `[2.0]` | 1.0 | 1.0 | 3.0 | 12.0 |
| 12.01 | `0x81` | `[4.0]` | 0.0 | 0.0 | 4.0 | 12.0 |

The input 0.75 also decodes to zero at scale 4, for a different reason. Its normalized value is `0.75 / 4 = 0.1875`, strictly below the midpoint of 0.25.

**Change only the scale policy.** Run this from the repository root. Both paths use the same 32 inputs and the same rounding function. The formulas below are for this finite, nonzero example.

```python
from math import ceil, floor, log2
from quantlab.formats import E2M1, EXAMPLE, decode_element, encode, nearest

block = EXAMPLE[:16] + [-0.5, 1.0, 3.0, 12.01] * 4
peak = max(map(abs, block))

def restore(scale):
    codes = [nearest(x / scale, E2M1) for x in block]
    return [decode_element(code, E2M1) * scale for code in codes]

cover = 2 ** ceil(log2(peak / 6))
align = 2 ** floor(log2(peak)) / 4
assert restore(cover) == encode(block, "mxfp4").decode()
# Show the decoded values for 1.0, 3.0 and 12.01.
print(cover, restore(cover)[17:20])  # 4   [0.0, 4.0, 12.0]
print(align, restore(align)[17:20])  # 2.0 [1.0, 3.0, 12.0]
```

Both policies reconstruct the peak as 12. At scale 4, the normalized value 3.0025 rounds to 3. At scale 2, the normalized value 6.005 exceeds the E2M1 range and saturates at 6. Looking only at the peak would hide the different errors on the other weights.

## What happens exactly at the endpoint?

For a peak of 0.75, the smallest covering scale is 0.125. A floating-point implementation of the logarithmic formula can disagree with direct range comparisons. [Trace one scale byte through 32 weights](../cases/mxfp4-boundary/README.md) using a synthetic example from an H20 check. Run the CPU control first, then probe your own device if available.

## Check the block size at the reader

A row of 96 values has three MXFP4 blocks, so expect 48 data bytes and three scale bytes before any padding. Check the logical shape, scale order and packing convention before decoding. [NVFP4](07-nvfp4.md) uses the same E2M1 elements with a different scale layout.

[Next · MXFP8](09-mxfp8.md) · [Guide](../README.md)
