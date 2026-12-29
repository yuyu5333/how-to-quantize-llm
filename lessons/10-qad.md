# 10 · When is distillation worth trying?

Suppose the packed checkpoint loads correctly and the best PTQ recipe still misses your quality target. Quantization-aware distillation (QAD) lets the student learn under the rounding constraints it will encounter during inference. The original model acts as a frozen teacher. Only the student ships.

## Separate three artifacts

| Stage | What to persist | Check before moving on |
| --- | --- | --- |
| Initialize | Calibrated fake-quantized student and calibration manifest | For W4A4, inspect both weight and activation quantizers. Confirm the intended modules executed. |
| Train | Student parameters, quantizer state and optimizer checkpoints | Align vocabularies, tokenization, masks and positions. Evaluate the endpoint on held-out inputs. |
| Export | Packed weights, scales, architecture and processor assets | Load with a clean process and no path to the teacher. Compare with the training-time simulation. |

During training, a forward pass rounds and reconstructs values so that the loss reflects quantization. A straight-through estimator (STE) supplies an approximate gradient through rounding. The optimizer can update continuous parameters even when the forward value lies on a discrete grid. Actual low-bit packing happens at export.

## What can the optimizer change?

In a **weight update**, the optimizer adjusts continuous parameters while the forward pass simulates quantization. In a **scale-only update**, it changes the learned ranges while weights stay frozen. Compare both with a direct PTQ baseline. Keep the structure and number of inference passes fixed.

For a small check, save the decoded output of one layer before and after export. If the training-time output changed but the reloaded values stayed identical, check whether the exporter used the learned ranges or recalculated them from scratch. For a multimodal model, also verify that the processor and every required branch survive reloading.

## A one-position alignment test

For a token sequence `[prompt, answer_1, answer_2, pad]`, suppose the labels are `[−100, answer_1, answer_2, −100]`. The logits at positions **0 and 1** predict the two answer tokens. Masking logits with the unshifted label positions would train the second answer and the padding prediction instead.

```python
labels = [-100, 12, 34, -100]
positions = [i for i, label in enumerate(labels[1:]) if label != -100]
assert positions == [0, 1]
```

Use the same selected positions for student and teacher. A logits-based KL loss compares distributions over the entire vocabulary at those positions. Record the order of the two distributions because KL is asymmetric. Gathering the selected rows before converting to FP32 can reduce temporary allocations. Log empty supervision masks so a zero loss never gets mistaken for progress.

## Decide on the exported student

Compare against direct PTQ on the same held-out prompts. Check next-token metrics and free generation, then record full package bytes, target-device latency and peak inference memory. A smaller validation loss by itself cannot justify a deployment change. The [synthetic sum experiment](../cases/deployment.md) shows how a smaller local error can produce a worse final answer.

[Next · KV cache](11-kv-cache.md) · [Guide](../README.md)
