# NVIDIA Model Optimizer · What gets exported?

[NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer), also called **ModelOpt**, is NVIDIA's toolkit for optimizing deep learning models. Its PyTorch quantization API lives in `modelopt.torch.quantization`. The package distribution is `nvidia-modelopt`. This guide follows one path through the project, from post-training quantization (PTQ) to a checkpoint that a separate runtime can load.

Imagine that the quantization summary reports four-bit weights. How would you show that the saved checkpoint contains packed codes and that the serving engine uses them? Each step below answers a different part of that question.

## Follow the quantizers through PyTorch

Read the [PyTorch quantization guide](https://nvidia.github.io/Model-Optimizer/guides/_pytorch_quantization.html) with a supported floating-point model in mind. The examples alias the quantization module as `mtq`.

| Step | Where to look | Evidence to record |
| --- | --- | --- |
| Choose the configuration | A preset such as `mtq.NVFP4_DEFAULT_CFG` and its matching rules | Which weight and input quantizers are enabled, their axes and block sizes |
| Collect statistics | The `forward_loop` passed to `mtq.quantize(model, config, forward_loop)` | Which modules ran and which inputs supplied their ranges |
| Inspect coverage | `mtq.print_quant_summary(model)` | Quantizers actually attached to representative attention, expert and output modules |
| Export | [`export_hf_checkpoint`](https://nvidia.github.io/Model-Optimizer/deployment/3_unified_hf.html) from `modelopt.torch.export` | Saved weight dtypes, scale keys, shapes and checkpoint configuration |

Start each comparison from a fresh copy of the same source. Quantization modifies the PyTorch model. Reusing that instance for a second recipe can confound the result. For MoE models, count the experts reached during calibration and investigate any unobserved activation ranges.

The standard fake-quantization path simulates rounding in PyTorch. It can tell you how the outputs change. To measure package size, inspect the export. To measure speed, run the intended serving engine. ModelOpt also documents a [compressed-weight workflow](https://nvidia.github.io/Model-Optimizer/guides/_compress_quantized_models.html) for reducing memory during optimization.

## Read a scale budget before an export

Use this offline arithmetic check from the tutorial root. It exercises the [tutorial's NVFP4 encoder](../lessons/07-nvfp4.md) and does not import ModelOpt.

```python
from quantlab.formats import encode

tile = encode([1.0] * 16 + [4.0] * 16, "nvfp4")
print(len(tile.data), len(tile.scales), len(tile.global_bytes))
assert tile.size() == 22
```

The toy layout stores 16 data bytes, two block-scale bytes and one four-byte tensor multiplier. Real exports may add activation scales or arrange blocks differently. Inspect the stored shapes and scale convention before predicting bytes. In the [Qwen export](../cases/qwen-27b/README.md), each selected projection had two global values.

## Check the exported checkpoint

The [unified Hugging Face export guide](https://nvidia.github.io/Model-Optimizer/deployment/3_unified_hf.html) describes quantized weights and scales in Safetensors and the accompanying `hf_quant_config.json`. Check the selected exporter and runtime versions for the exact layout. Preserve tokenizer, processor and chat-template assets. Open the export in a new process and compare three outputs on the same held-out inputs.

1. **Floating point versus simulated.** This estimates the effect of the quantizers and their calibration.
2. **Simulated versus reloaded.** A discrepancy suggests checking the loader, scales, routing and fused operations.
3. **Reloaded versus deployed.** Record the actual kernel path, then compare quality, prefill and decode timings, peak GPU memory and total package bytes under a fixed workload.

The [MiniMax exercise](../cases/minimax-m3/README.md) shows how to isolate the activation change with fixed routes. A second test with the real router enabled is needed to detect expert selection changes. If calibration cannot recover quality, the same PyTorch guide explains quantization-aware training. [Distillation under quantization](../lessons/10-qad.md) adds a teacher objective and requires a separate training comparison.

[Read the LLM Compressor workflow](llm-compressor.md) · [Compare the tools](../README.md#choose-a-quantization-toolkit)
