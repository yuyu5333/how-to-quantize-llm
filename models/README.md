# Four model families, four checks before conversion

## Inspect the bundled examples offline

From the repository root, run any command below with Python 3.9 or newer. The [inspector](../quantlab/inspect_config.py) uses only the standard library. It reads local JSON without following links, importing model code or opening weights.

```bash
python3 -m quantlab.inspect_config cases/kimi-k2.5/source.json
python3 -m quantlab.inspect_config cases/deepseek-v4-flash/source.json
python3 -m quantlab.inspect_config cases/glm-5.1/source.json
python3 -m quantlab.inspect_config cases/minimax-m3/source.json
```

Start with Kimi. Each `source.json` pairs a publisher URL with selected `fields`. The inspector labels this input as `excerpt`. Look under `declared_quantization` for the text model's packed format, symmetric four-bit integer weights, groups of 32 and six `ignore` patterns.

- A `null` count means the supplied fields do not establish the answer. Kimi's excerpt omits the layer layout and vision section, so both `routed_layers` and `vision_config_present` are `null`.
- An empty `declared_quantization` list means the reader found no recognized settings under `quantization_config`. Check `quantization_evidence` to see whether the input was an excerpt or a model configuration. Neither result proves a checkpoint is unquantized. Expert dtypes appear separately.

## Optional comparison with the publisher's file

To check the included Kimi excerpt against the full configuration, save the [pinned JSON](https://huggingface.co/moonshotai/Kimi-K2.5/resolve/94b44e57fb4797fde1c1872bed70aef3c93a07f6/config.json) as `outputs/kimi.json`. If you have network access and curl, you can use the following commands from the repository root.

```bash
mkdir -p outputs
curl -fsSL --max-time 30 https://huggingface.co/moonshotai/Kimi-K2.5/resolve/94b44e57fb4797fde1c1872bed70aef3c93a07f6/config.json -o outputs/kimi.json
```

Once the file is available, run `python3 -m quantlab.inspect_config outputs/kimi.json` and `python3 -m quantlab.cases kimi --check --config outputs/kimi.json`. The second command checks every field in the excerpt, including the order of lists, and allows extra fields in the full file.

At the revision below, the same weight settings appear alongside `vision_config_present: true`, 60 routed layers and 23,040 expert instances. The inspector reports what the file declares. It cannot verify the contents of the shards.

| Pinned publisher file | What to inspect first | Failure it can prevent |
| --- | --- | --- |
| [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json) | Expert dtype alongside the top-level quantization method | Treating a mixed-format checkpoint as uniform FP8 |
| [GLM-5.1](https://huggingface.co/zai-org/GLM-5.1/blob/26e1bd6e011feb778d25ae34b09b07074139d92d/config.json) | Dense prefix and MoE frequency | Selecting dense or attention weights as routed experts |
| [Kimi-K2.5](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/config.json) | Quantization metadata under the text configuration | Requantizing packed integers as if they were floating-point weights |
| [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe/config.json) | Per-layer routing mask and expert count | Budgeting only the experts activated by a token |

## DeepSeek · Read both precision declarations

The [V4-Flash excerpt](../cases/deepseek-v4-flash/source.json) specifies FP4 experts alongside an FP8 quantization section with E4M3 values, UE8M0 scales and a 128 × 128 weight block. A reader that dispatches every matrix through the FP8 decoder could interpret two packed four-bit values as one byte-wide element.

Before changing precision, pick one expert and one non-expert projection. For each, match the weight key to its scale keys, inspect the stored dtype and compare the physical shape with the logical shape. Decode a small slice using the format associated with that particular tensor. Compare it with the source loader before doing a second quantization. A declaration of FP4 alone does not tell you the scale layout.

[Experiment · Compare two encodings at equal storage](../cases/deepseek-v4-flash/README.md)

## GLM · Exclude dense layers before counting experts

The [GLM-5.1 excerpt](../cases/glm-5.1/source.json) lists 78 hidden layers, three initial dense layers and an MoE frequency of one. That leaves 75 routed layers with 256 routed experts each. The expected inventory is **19,200 logical expert instances**. This count excludes shared experts, attention indexers and any auxiliary prediction layers.

Compare the expected layer indices with the names in the shard index. If an attention indexer matches your expert selector, narrow the selector. If no experts match, check whether the exporter fused the expert dimension into a tensor. A fused representation can preserve all experts with far fewer keys.

[Experiment · Audit split and stacked expert projections](../cases/glm-5.1/README.md)

## Kimi · Look inside the text model

The [Kimi-K2.5 excerpt](../cases/kimi-k2.5/source.json) places the packed format under `text_config.quantization_config`. Check the `ignore` patterns before choosing a decoder. They exclude self-attention and shared experts, among other targets. An excluded weight's actual dtype still needs verification.

For a language-only experiment, first establish which weights are already packed. If you want to test a new quantizer against an original floating-point source, select a verified floating-point checkpoint. Decoding four-bit weights to BF16 cannot recover discarded precision. Keep vision and projector assets intact and test an image-text input after reloading.

[Experiment · Measure a second INT4 rounding step](../cases/kimi-k2.5/README.md)

## MiniMax · Count stored experts separately from active experts

In the [MiniMax-M3 excerpt](../cases/minimax-m3/source.json), `text_config.moe_layer_freq` is a list. It marks 57 of 60 text layers as routed. Each has 128 local experts and a token selects four. A full logical inventory includes **57 × 128 = 7,296** expert instances. Sizing it with 57 × 4 would underestimate the routed expert count by a factor of 32.

Use the active count for a first estimate of per-token expert work. Use the complete inventory for checkpoint storage. For per-device memory, also account for expert sharding and replication. The number of experts alone does not give the number of stored bytes.

[Experiment · Change activation precision with fixed routes](../cases/minimax-m3/README.md)

## Make the comparison reproducible

Save the publisher revision, selected logical names and dtypes, group axis and size, scale representation, activation policy and loader version. Keep the same calibration and evaluation inputs across candidates. Recheck the manifest after conversion. A model update can change the fields above even when the family name stays the same.

[Practice on synthetic names](../lessons/05-data-free.md) · [Inspect the Qwen export](../cases/qwen-27b/README.md) · [Guide](../README.md)
