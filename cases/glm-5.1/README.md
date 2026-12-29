# GLM-5.1 · How can 75 missing keys hide 19,200 matrices?

In this synthetic index the strictest-looking selector finds 38,400 legitimate tensors and touches no protected layers. It still leaves **one third of the routed projections** in FP16. The overlooked tensors each contain an entire stack of experts.

![Missed routed projections and unintended selections under four synthetic policies](comparison.svg)

## Derive an independent target

The [pinned GLM-5.1 configuration](https://huggingface.co/zai-org/GLM-5.1/blob/26e1bd6e011feb778d25ae34b09b07074139d92d/config.json) gives 78 hidden layers, three initial dense layers, an MoE frequency of one and 256 routed experts per MoE layer. One additional shared expert sits outside the target.

1. Count `78 − 3 = 75` routed layers.
2. Count `75 × 256 = 19,200` routed **expert instances**.
3. Model gate, up and down projections separately. That gives `19,200 × 3 = 57,600` logical **matrices**. A router that chooses experts is a different object from a gate projection inside one expert.

The two occurrences of 19,200 in this case count different things. The number of missed matrices below happens to equal the total number of expert instances because one third of the layers use stacks and we model three projections per expert.

## Build a deliberately mixed index

```bash
python3 -m quantlab.cases glm --check
```

The [index generator](../../quantlab/cases/glm.py) numbers layers from zero. In the 25 routed layers whose index is divisible by three, it stacks all 256 experts for each projection. The other 50 routed layers have separate numbered keys. We add one attention projection per layer, three projections per initial dense layer, three shared projections and a router per routed layer. Names, packing choices and the pattern of stacks are invented for the exercise. No checkpoint tensors are downloaded.

| Policy | Keys | Routed hits | Missed | Spill | Routed GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Projection suffix | 38,787 | 57,600 | 0 | 312 | 379.6875 |
| Shared or routed | 38,700 | 57,600 | 0 | 225 | 379.6875 |
| Numbered only | 38,400 | 38,400 | 19,200 | 0 | 703.1250 |
| Split and stacked | 38,475 | 57,600 | 0 | 0 | 379.6875 |

**Keys** counts selected physical entries. **Routed hits** and **Missed** count logical target matrices. **Spill** counts selected matrices that should stay unchanged. Each key carries an independent eligibility flag and multiplicity so the selector cannot define its own ground truth.

- The suffix policy includes 78 attention, 9 dense and 225 shared matrices. Its routed byte estimate looks perfect despite all 312 mistakes.
- Including all shared and routed paths still changes 225 protected matrices.
- Requiring a numbered expert drops `25 × 3` keys, each worth 256 matrices.
- Recognizing both layouts covers all targets with `50 × 256 × 3 + 25 × 3 = 38,475` keys.

## Price the miss

The configured hidden and expert widths are 6,144 and 2,048. Assume three projections without biases per routed expert with those dimensions, transposing the down projection. Both dimensions divide evenly by 32. Only routed weights enter this estimate.

```python
elements = 6144 * 2048
fp16 = elements * 2
int4 = elements // 2 + (elements // 32) * 2
assert int4 == 7_077_888
assert 19_200 * (fp16 - int4) / 2**30 == 323.4375
```

At two FP16 scale bytes per group, each selected matrix occupies 6.75 MiB instead of 24 MiB. The missed third costs **323.4375 GiB** in this hypothetical layout. File headers, alignment, other components and any savings from touching protected weights are excluded. Use the shard manifest to determine actual checkpoint sizes.

## Before accepting an export

Record the expert dimension and projection count next to each physical key. Reconcile counts per layer, then check for duplicate and missing expert IDs. A total can match even if one layer is missing and another is duplicated. For a real fused gate/up tensor also expand the projection dimension. Verify that each packed group stays inside one input row after any reshape.

[Public fields](source.json) · [Per-layer audit](observations.csv) · [Full results](results.csv) · [Selecting experts](../../lessons/05-data-free.md) · [Guide](../../README.md)
