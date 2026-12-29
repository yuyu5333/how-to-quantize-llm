# 07 · NVFP4 starts with a four-bit float

Run `python3 -m quantlab.formats --format nvfp4`. We will decode its first byte, account for the scale overhead and see why a global scale changes the meaning of every block.

## First, read a raw FP4 element

E2M1 uses one sign bit, two exponent bits and one fraction bit. The high bit supplies the sign. The remaining three bits select a magnitude. Both signs of zero have encodings.

| Low three bits | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Magnitude | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 |

Code `0xa` means −1 in E2M1 and −6 in signed INT4. A buffer can have exactly the expected length and decode to entirely different values if you choose the wrong table.

The [reference encoder](../quantlab/formats.py) rounds to the nearest finite level, picks an even code at a midpoint, and saturates beyond the endpoints. Try `python3 -m quantlab.formats --format fp4`. With no scales, the value 12 becomes 6.

## Separate clipping from rounding

Change the four copies of the peak and keep the other 28 weights fixed. Raw FP4 has no shared scale, so every unchanged weight keeps its code.

```bash
# Each 12 exceeds the largest finite magnitude of 6.
python3 -m quantlab.formats --format fp4 --peak 12

# The endpoint 6 is representable exactly.
python3 -m quantlab.formats --format fp4 --peak 6
```

| Peak | Clipped inputs | Squared error outside the range | Squared error inside the range | RMSE |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 4 | 144 | 0.5625 | 2.12546 |
| 6 | 0 | 0 | 0.5625 | 0.13258 |

Each clipped input contributes `(12 − 6)² = 36`. Add the two squared error columns, divide by **all 32 weights** and take the square root to recover RMSE. At peak 6 the remaining error comes from rounding values inside the range. For example, 0.75 lies halfway between 0.5 and 1 and rounds to 1.

## Add two levels of scaling

In the one-dimensional NVFP4 recipe used here, each 16-element block gets a positive E4M3 scale. All blocks share a single FP32 multiplier M. Some libraries store its reciprocal. Check which convention you are reading before multiplying or dividing.

1. Set M to `448 × 6 / tensor_peak`. Use 1 for an all-zero tensor.
2. For each block, round `block_peak × M / 6` to a representable E4M3 scale S. This implementation floors S at the smallest positive E4M3 subnormal, 2⁻⁹.
3. Round each `x × M / S` to E2M1 using the **stored** S. Reconstruct with `E2M1(code) × S / M`.

Here 448 is the maximum finite E4M3 value and 6 is the maximum E2M1 value. This lab treats the vector as one weight tensor and uses linear scale storage. The same model can have a separate calibrated global multiplier for activation quantization.

## Decode the sample

The first 16 entries repeat `[0.125, −0.25, 0.75, 1.5]`. The next 16 repeat `[−0.5, 1, 3, 12]`. The tensor peak is 12, so M is 224.

| Block | Peak | E4M3 scale | Scale byte | Dequantization scale S/M |
| --- | ---: | ---: | --- | ---: |
| First | 1.5 | 56 | `0x66` | 0.25 |
| Second | 12 | 448 | `0x7e` | 2 |

The first two values become 0.5 and −1 on the normalized grid. Their codes are 1 and 10. Place the first in the low nibble and the second in the high nibble to get **`0xa1`**. In the second block −0.5 normalizes to −0.25, a tie that rounds to negative zero.

The weight payload takes **16 + 2 + 4 = 22 bytes**. For a large aligned tensor of N weights this becomes `4.5 + 32/N` bits per weight. Adding a second global value for the input changes the accounting, as in the [Qwen checkpoint](../cases/qwen-27b/README.md).

See [NVIDIA's NVFP4 format overview](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) for the two-level layout. The lab uses Python arithmetic between encoded values and makes no bitwise kernel parity claim.

[Next · MXFP4](08-mxfp4.md) · [Guide](../README.md)
