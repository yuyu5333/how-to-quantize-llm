# Four model families, four checks before conversion

A model name rarely tells you what is inside its shards. Before converting a checkpoint, answer four questions. Where are its precision settings? Which layers contain experts? Are any weights already packed? How many experts must the checkpoint store?

These examples use the publishers' public configuration files. They describe metadata and give checks you can repeat. They do not report model accuracy or speed.

| Public configuration | What to inspect first | Failure it can prevent |
| --- | --- | --- |
| [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) | Expert dtype alongside the top-level quantization method | Treating a mixed-format checkpoint as uniform FP8 |
| [GLM-5.1](https://huggingface.co/zai-org/GLM-5.1/blob/main/config.json) | Dense prefix and MoE frequency | Selecting dense or attention weights as routed experts |
| [Kimi-K2.5](https://huggingface.co/moonshotai/Kimi-K2.5/blob/main/config.json) | Quantization metadata under the text configuration | Requantizing packed integers as if they were floating-point weights |
| [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/config.json) | Per-layer routing mask and expert count | Budgeting only the experts activated by a token |

## Inspect a file locally

Run from the repository root with Python 3.9 or newer. This example downloads a public JSON configuration only. Substitute any local configuration file to work offline.

```bash
mkdir -p outputs
curl -fsSL https://huggingface.co/moonshotai/Kimi-K2.5/raw/main/config.json -o outputs/kimi.json
python3 -m quantlab.inspect_config outputs/kimi.json
```

The [inspector](../quantlab/inspect_config.py) only parses JSON. It does not import remote model code, access tensor files or infer precision from a filename. A null count means the metadata did not establish a supported layer layout. An empty list of declarations does not prove every weight is floating point.

## DeepSeek · Read both precision declarations

The [V4-Flash configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json) specifies FP4 experts alongside an FP8 quantization section with E4M3 values, UE8M0 scales and a 128 × 128 weight block. A reader that dispatches every matrix through the FP8 decoder could interpret two packed four-bit values as one byte-wide element.

Before changing precision, pick one expert and one non-expert projection. For each, match the weight key to its scale keys, inspect the stored dtype and compare the physical shape with the logical shape. Decode a small slice using the format associated with that particular tensor. Compare it with the source loader before doing a second quantization. A declaration of FP4 alone does not tell you the scale layout.

[Experiment · Compare two encodings at equal storage](../cases/deepseek-v4-flash/README.md)

## GLM · Exclude dense layers before counting experts

The [GLM-5.1 configuration](https://huggingface.co/zai-org/GLM-5.1/raw/main/config.json) lists 78 hidden layers, three initial dense layers and an MoE frequency of one. That leaves 75 routed layers with 256 routed experts each. The expected inventory is **19,200 logical expert instances**. This count excludes shared experts, attention indexers and any auxiliary prediction layers.

Compare the expected layer indices with the names in the shard index. If an attention indexer matches your expert selector, narrow the selector. If no experts match, check whether the exporter fused the expert dimension into a tensor. A fused representation can preserve all experts with far fewer keys.

[Experiment · Audit split and stacked expert projections](../cases/glm-5.1/README.md)

## Kimi · Look inside the text model

The [Kimi-K2.5 configuration](https://huggingface.co/moonshotai/Kimi-K2.5/raw/main/config.json) has separate text and vision sections. Under `text_config.quantization_config`, the published weight group declares four-bit integers, groups of 32 and a packed format. The configuration also lists exclusions. Treat those as part of the format contract.

For a language-only experiment, first establish which weights are already packed. If you want to test a new quantizer against an original floating-point source, select a verified floating-point checkpoint. Decoding four-bit weights to BF16 cannot recover discarded precision. Keep vision and projector assets intact and test an image-text input after reloading.

[Experiment · Measure a second INT4 rounding step](../cases/kimi-k2.5/README.md)

## MiniMax · Count stored experts separately from active experts

In the [MiniMax-M3 configuration](https://huggingface.co/MiniMaxAI/MiniMax-M3/raw/main/config.json), `text_config.moe_layer_freq` is a list. It marks 57 of 60 text layers as routed. Each has 128 local experts and a token selects four. A full logical inventory includes **57 × 128 = 7,296** expert instances. Sizing it with 57 × 4 would underestimate the routed expert count by a factor of 32.

Use the active count for a first estimate of per-token expert work. Use the complete inventory for checkpoint storage. For per-device memory, also account for expert sharding and replication. The number of experts alone does not give the number of stored bytes.

[Experiment · Change activation precision with fixed routes](../cases/minimax-m3/README.md)

## Make the comparison reproducible

Save the publisher revision, selected logical names and dtypes, group axis and size, scale representation, activation policy and loader version. Keep the same calibration and evaluation inputs across candidates. Recheck the manifest after conversion. A model update can change the fields above even when the family name stays the same.

[Practice on synthetic names](../lessons/05-data-free.md) · [Inspect the Qwen export](../cases/qwen-27b/README.md) · [Guide](../README.md)
