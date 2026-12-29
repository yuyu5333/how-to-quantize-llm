# DeepSeek-V4-Flash · What fits in the same 25,089 bytes?

Two four-bit encodings of the same synthetic expert fit exactly the same budget. MXFP4 gives **15.96%** relative output error. INT4 with groups of 64 gives **20.79%**. What did the two encoders spend their scale bytes on?

![Equal storage costs and different expert errors on synthetic tiles](comparison.svg)

## Separate the two precision declarations

The [pinned DeepSeek configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json) declares `expert_dtype` as FP4, while `quantization_config` specifies FP8, E4M3, UE8M0 and a 128 × 128 weight block. It also lists 256 routed experts with six chosen per token. Applying the FP8 rule to every byte would misread a packed pair of four-bit elements.

This experiment uses **one synthetic expert tile and one synthetic companion tile**. We choose MXFP4 as one candidate layout. The FP4 declaration alone cannot establish how the publisher packed expert weights. Both tiles have 128 rows of 128 weights so we can compare policies at a fixed shape. We make no estimate of the total model size.

## Reproduce the comparison

Run from the repository root with Python 3.9 or later. Everything needed is local.

```bash
python3 -m quantlab.cases deepseek --check
```

The [experiment](../../quantlab/cases/deepseek.py) uses deterministic [input generation](../../quantlab/cases/common.py) with seeds 11 and 12 for the tiles and 13 for eight input vectors. Each group of 32 has a distinct draw for its amplitude and one larger value. All candidates start from the same FP16 expert. The companion stays encoded as FP8 in every row.

| Expert | Codes (B) | Scales (B) | Pair bytes | Expert error (%) |
| --- | ---: | ---: | ---: | ---: |
| FP16 expert | 32,768 | 0 | 49,153 | 0.0000 |
| MXFP4 | 8,192 | 512 | 25,089 | 15.9556 |
| INT4 / 128 | 8,192 | 256 | 24,833 | 25.4985 |
| INT4 / 64 | 8,192 | 512 | 25,089 | 20.7871 |
| INT4 / 32 | 8,192 | 1,024 | 25,601 | 16.5377 |

The code and scale columns count the expert alone. The pair includes both tiles. For each input `x` we compare the decoded expert's product with the FP16 product. Pool squared residuals across all 1,024 output coordinates, divide by the pooled squared reference outputs, take the square root and multiply by 100. The zero in the first row applies to the expert. The fixed companion has a separate **2.51%** relative weight error.

## Follow the scale bytes

- **FP8 companion.** One E4M3 byte per value plus one exponent byte gives 16,385 bytes. Use the smallest power of two that covers the tile peak divided by 448.
- **MXFP4 expert.** Each group of 32 shares one exponent byte. There are 512 groups. Pack 16,384 E2M1 values into 8,192 bytes.
- **INT4 expert.** Each group shares a two-byte FP16 scale. At group size 64, the 256 scales occupy the same 512 bytes. The signed integer grid has uniform spacing. MXFP4 uses a nonuniform grid and twice as many groups.

The comparison at 25,089 bytes changes both the grid and group size. To isolate group size, read just the three INT4 rows. Going from 128 to 32 spends 768 additional bytes and reduces error by about 8.96 percentage points on these probes. A ranking on different weights needs fresh measurements.

## Catch a loader error with one byte

```python
from quantlab.formats import E2M1, decode_element
from quantlab.packing import unpack_int4

byte = 0x97
fp4 = [decode_element(q, E2M1) for q in (byte & 15, byte >> 4)]
assert fp4 == [6.0, -0.5]
assert unpack_int4(bytes([byte]), 2) == [7, -7]
```

Both decoders consumed one byte and returned two values. Shape checks alone would pass. On a checkpoint, pair one expert and one ordinary projection with their scale tensors, verify the grouping axis and compare decoded slices with the publisher's loader. Retain a floating-point source when testing a different quantizer.

[Public fields](source.json) · [Per-probe sums](observations.csv) · [Full results](results.csv) · [MXFP4 lesson](../../lessons/08-mxfp4.md) · [Guide](../../README.md)
