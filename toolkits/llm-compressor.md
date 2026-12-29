# LLM Compressor · Start with the checkpoint or the model?

[vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) is the compression toolkit in the vLLM project. The Python package is `llmcompressor`. It prepares checkpoints. [vLLM](https://github.com/vllm-project/vllm) is a separate inference engine that can serve compatible exports. A third project, [compressed-tensors](https://github.com/vllm-project/compressed-tensors), describes and serializes compressed weights.

Suppose you have a directory of Safetensors shards and want to reduce just the routed experts. First decide whether the algorithm needs to observe a forward pass. That choice determines which parts of the repository to read.

## Pick an entry point

| Question | [`model_free_ptq`](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/entrypoints/model-free-ptq/) | [`oneshot`](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/entrypoints/oneshot/) |
| --- | --- | --- |
| What does it operate on? | Checkpoint tensors without constructing a Transformers model | A loaded model and a compression recipe |
| Where do I start? | Inspect shard keys, tensor shapes and existing scales | Inspect model modules and prepare the tokenizer or processor |
| When is it useful? | A supported data-free scheme such as block FP8 | Calibration-dependent methods such as AWQ and GPTQ, or a data-free recipe |
| How do I direct the output? | Set `save_directory` to a new directory | Set `output_dir` and inspect the saved model and recipe |

The [entry-point comparison](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/entrypoints/) gives the current limitations. Check the documentation for your installed version. The public configuration excerpts in this tutorial contain no tensors and cannot be passed as models.

## Read a data-free conversion

Start in the [model-free guide](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/entrypoints/model-free-ptq/). Follow `model_stub` to the checkpoint, `scheme` to a preset, and `save_directory` to the destination. Use `config` for separate groups of targets with different schemes. Before converting, turn the proposed matches into a table of logical matrices.

Run this small check from the tutorial root. It uses our [synthetic GLM index](../cases/glm-5.1/README.md) and requires no toolkit installation.

```python
import json
from pathlib import Path
import quantlab
from quantlab.cases.glm import inventory

root = Path(quantlab.__file__).resolve().parent.parent
source = root / "cases/glm-5.1/source.json"
fields = json.loads(source.read_text())["fields"]
for layer in (2, 3, 4):
    sizes = [n for _, n, wanted in inventory(fields, layer) if wanted]
    print(layer, len(sizes), sum(sizes))
```

Layer 2 has no targets. Layers 3 and 4 both contain 768 target matrices, represented by three stacked keys and 768 separate keys respectively. A recipe that only recognizes numbered keys will skip layer 3. On a real export, verify the expert axis from the shape and confirm which scale tensor belongs to each weight. The [DeepSeek case](../cases/deepseek-v4-flash/README.md) adds a second complication when different parts of the checkpoint use different formats.

## Read a calibrated conversion

Follow an example in the [`oneshot` guide](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/entrypoints/oneshot/). Read the recipe before the dataset parameters. A modifier specifies the transformation. Its target and exclusion rules determine which modules participate. The calibration inputs then determine what activation statistics the modifier observes.

For example, the [dynamic FP8 recipe](https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/quantization_w8a8_fp8/) uses per-channel weight scales and per-token activation scaling. A static activation recipe needs representative forward passes to set its ranges. For a multimodal model, first confirm that the processor feeds images through the intended modules. A successful text-only run cannot validate that path.

## Inspect the saved result

1. Follow the [saving guide](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/saving_a_model/). Check the compressed shards, quantization configuration, processor assets and saved recipe together.
2. Compare the output keys with the input manifest. For a [packed Kimi source](../cases/kimi-k2.5/README.md), document whether you preserved codes, changed layout or rounded again.
3. Load the export in a clean process with your intended runtime. Reconcile missing or unused scales before scoring outputs. The [Qwen case](../cases/qwen-27b/README.md) shows why a seemingly small prefix mismatch matters.

[Read the ModelOpt workflow](modelopt.md) · [Compare the tools](../README.md#choose-a-quantization-toolkit)
