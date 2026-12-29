# Kimi-K2.5 · What changes when the source is already INT4?

Two conversions of one synthetic matrix produce a 1,584-byte projection with identical shapes, group sizes and data types. Starting from FP16 gives **24.41%** relative output error. Starting from a decoded INT4 copy gives **25.39%**. The destination metadata cannot tell you which path was taken.

![Synthetic INT4 conversion paths compared with their common FP16 source](comparison.svg)

## Look inside the text configuration

The [pinned Kimi-K2.5 configuration](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/config.json) puts the relevant fields under `text_config.quantization_config`. The declared format is `pack-quantized`. The weight group specifies symmetric four-bit integers in groups of 32. The full configuration also contains exclusions. A top-level search can overlook an already compressed text branch.

For this experiment we create our own FP16 source, then encode a copy with the public bit width and group size. That gives us a reference normally unavailable when starting from packed weights. The [educational INT4 encoder](../../quantlab/linear.py) uses signed codes from −7 to 7, FP16 scales and the low nibble first. The example makes no assumption about the exact packing order in the released shards.

## Hold the destination fixed

```bash
python3 -m quantlab.cases kimi --check
```

The [experiment](../../quantlab/cases/kimi.py) generates a 24 × 128 text projection with seed 21 and 16 input vectors with seed 22. **Original** is the first INT4 copy. **Repack** decodes it and quantizes it again with the same groups. **Direct** starts from the FP16 source. **Via INT4** starts from the decoded original and changes the grouping. The same 384 output coordinates are compared throughout.

| Path | Weight bytes | Vs FP16 (%) | Vs original (%) |
| --- | ---: | ---: | ---: |
| Original / 32 | 1,728 | 15.8824 | 0.0000 |
| Repack / 32 | 1,728 | 15.8824 | 0.0000 |
| Direct / 64 | 1,632 | 21.1060 | 14.4936 |
| Via INT4 / 64 | 1,632 | 20.8078 | 12.6488 |
| Direct / 128 | 1,584 | 24.4142 | 21.2810 |
| Via INT4 / 128 | 1,584 | 25.3944 | 18.4495 |

Each percentage is `100 × ‖candidate − reference‖₂ / ‖reference‖₂` over the concatenated projection outputs. The first comparison uses FP16 as the reference. The second uses the decoded original INT4 projection. These two questions matter in different situations.

- **Preserving an existing deployment.** The same-group control reproduces the original bytes on this fixture. It still has 15.88% error against FP16. Loading the original into a wider dtype cannot restore lost information.
- **Choosing a new format.** Merging four groups into one saves 144 bytes. The 1,536 code bytes stay constant while 96 FP16 scales become 24. The two paths differ because the second quantizer sees rounded inputs.
- **Interpreting a surprise.** At group size 64 the two-stage path actually gives slightly lower error against FP16. Rounding errors can cancel for these probes. Neither path wins for every group size.

## Watch a single code flip

```python
import struct
from quantlab.linear import encode

w = [0.375, 1.0] + [0.0] * 30 + [2.0] + [0.0] * 31
first = encode(w, 4, 32)
assert first.decode()[0] == 0.428466796875
direct = encode(w, 4, 64)
via = encode(first.decode(), 4, 64)
assert max(first.decode()) == 1.99951171875
assert struct.unpack("<e", direct.scales)[0] == 0.28564453125
assert direct.scales == via.scales
assert direct.codes()[0] == 1
assert via.codes()[0] == 2
```

The direct peak is 2. After the first pass it is 1.99951171875. Both paths store the same merged FP16 scale of 0.28564453125. The first pass moved 0.375 to exactly halfway between the new codes 1 and 2. The encoder rounds that tie to even. Both destination rows occupy 34 bytes.

## Before touching a multimodal checkpoint

Determine which text tensors have packed codes and matching scales, then check the vision and projector tensors separately. Preserve untargeted assets and their tensor identities. For a pure layout change, compare decoded values after reload before considering any new rounding. For a new quantization study, record the precision and revision of the source. A text-only toy projection cannot reveal a regression in image inputs or language quality.

[Public fields](source.json) · [Per-probe sums](observations.csv) · [Full results](results.csv) · [Packing lesson](../../lessons/04-packing.md) · [Guide](../../README.md)
