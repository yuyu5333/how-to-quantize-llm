# Why does a four-bit 27B model still take 18.56 GiB?

A four-bit estimate for all 27,781,427,952 parameters gives 12.94 GiB. The actual Qwen3.8-27B AWQ NVFP4 package took **18.56 GiB**. Most of the gap comes from parameters that stayed in BF16. The archived totals let us separate the tensor payload from the remaining file overhead.

![Measured size and top-1 agreement](comparison.svg)

## Rebuild the comparison

Run `python3 -m quantlab.report` from the repository root. Add `--plot` to regenerate the chart. The script combines [package bytes](packages.csv) with [four groups of historical observations](observations.csv). It multiplies each group's mean negative log-likelihood (NLL) by its token count before averaging. An unweighted mean would give 79 GUI positions as much influence as 192 OCR positions.

| Checkpoint | Whole package | Same top choice as BF16 | Correct next token | NLL ↓ |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 51.77 GiB | 561/561 | 353/561 | 1.6353 |
| Official FP8 | 28.77 GiB | 538/561 | 355/561 | 1.6419 |
| AWQ NVFP4 | 18.56 GiB | 485/561 | 346/561 | 1.7254 |

**Which number answers your question?** Agreement asks how often the compressed model would make the same greedy choice. Label accuracy asks how often it would pick the annotated next token. NLL also cares about the probability assigned to that token. FP8 picked two more labels correctly than BF16, yet its NLL rose slightly. Twelve examples cannot establish a quality advantage.

These are archived H20 results. A separate calibration set contained 64 examples. The held-out set contained three examples each of image captioning, question answering, OCR and GUI dialogue, with duplicate images removed before splitting. All three runs used the same processor, images, chat template and ground-truth answer prefixes. We scored up to 64 answer positions per example, with one vote per position. This measures teacher-forced predictions. An early mistake in free generation would change the rest of the prefix.

## Reconcile the NVFP4 package

606 projections contain 24,806,453,248 weights, or 89.29% of the original parameters. Each group of 16 gets a one-byte E4M3 scale. Each projection also needs two FP32 global values, one for its weights and one for its inputs.

| Component | Calculation | Bytes |
| --- | --- | ---: |
| Packed E2M1 codes | 24,806,453,248 ÷ 2 | 12,403,226,624 |
| Block scales | 24,806,453,248 ÷ 16 | 1,550,403,328 |
| Global values | 606 × 2 × 4 | 4,848 |
| Parameters kept in BF16 | (27,781,427,952 − 24,806,453,248) × 2 | 5,949,949,408 |
| Tensor payload | Sum of the four rows | 19,903,584,208 |
| Headers, metadata and other files | Package minus payload | 23,712,992 |
| **All files** | **18.56 GiB** | **19,927,297,200** |

**Why add 4.16 GiB when the BF16 tensors occupy 5.54 GiB?** The 12.94 GiB estimate already assigns four bits to every parameter. Each retained BF16 parameter adds twelve more bits. Start from that estimate or sum the components in the table. Adding the full cost of BF16 to the estimate would count those four bits twice.

```python
total, packed = 27_781_427_952, 24_806_453_248
baseline = total // 2
extra_bf16 = (total - packed) * 12 // 8
payload = baseline + extra_bf16 + packed // 16 + 606 * 2 * 4
overhead = 19_927_297_200 - payload
assert payload == 19_903_584_208 and overhead == 23_712_992
print(f"BF16 increment: {extra_bf16 / 2**30:.2f} GiB")
```

The overhead is a residual calculated by subtraction. The CSV files let you recompute the comparison, but verifying individual files, loader behavior or peak memory would require the original artifacts and runtime.

Across 18 shards, the payload comprises 606 packed tensors, 606 block-scale tensors, 1,212 global values and 593 BF16 tensors. Of those BF16 tensors, 236 normalization parameters changed to absorb AWQ scaling. The other 357 matched the source bytes. A dtype check alone would miss that distinction.

## Check coverage before comparing precision

| Main model projections | FP8 | NVFP4 |
| --- | ---: | ---: |
| Language MLP | 192 | 192 |
| Full attention | 64 | 64 |
| Linear attention | 144 | 240 |
| Vision and merger | 0 | 110 |
| **Total** | **400** | **606** |

FP8 kept the vision branch and two linear attention projections per relevant block in BF16. It also quantized seven auxiliary multi-token prediction (MTP) projections outside this count. MTP did not run in this forward pass. The 10.21 GiB difference between the packages includes changes in coverage, scale formats and precision.

### A loader bug that looked like a bad checkpoint

The FP8 run initially found only **336** quantized projections and reported **64 unused scale keys**. With Transformers 5.10.1, a prefix rule for `mlp.gate` also matched `mlp.gate_proj`. We changed the matching rule in memory, leaving the checkpoint untouched. A literal module path should match itself or a child separated by a dot.

```python
def excluded(name, root):
    return name == root or name.startswith(root + ".")

assert excluded("mlp.gate.weight", "mlp.gate")
assert not excluded("mlp.gate_proj", "mlp.gate")
```

After the fix we checked all 400 FP8 modules, their block shapes, dynamic activations and weight dtypes. All three loads reported zero missing, unused or mismatched keys and zero loading errors.

## Trust the reloaded path

The exporter’s own NVFP4 simulation gave **63.99%** label accuracy. A fresh load through the top-level model gave **61.68%**. The latter is the result used here. FP8 ran via Triton, while the NVFP4 loader decompressed weights and simulated quantization through compressed-tensors 0.17.1. The two paths do not isolate a kernel or algorithm effect.

The export process peaked at 53.34 GiB of PyTorch allocations across calibration, conversion and internal replay. Native NVFP4 serving latency, peak inference memory, MTP decoding and free-generation quality remain unmeasured. The grouped data support the arithmetic above. They cannot reproduce a model forward pass.

[Understand NVFP4 scales](../../lessons/07-nvfp4.md) · [Back to the guide](../../README.md)
