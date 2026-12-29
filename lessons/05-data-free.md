# 05 · Which weights should you quantize?

Data-free post-training quantization (PTQ) computes weight scales from the checkpoint itself. If a runtime supports dynamic activation quantization, it can estimate activation scales as tokens arrive. You still need representative inputs to measure the quality of the result.

## Define the target before the bit width

In a mixture-of-experts (MoE) layer, a router selects experts for each token. Imagine that you want to quantize only routed expert projections. Start with a set of expected logical names and compare it with the set selected by your converter. Keep routers, shared experts and attention projections outside this particular exercise.

Here is a synthetic two-layer example with three experts per layer. It deliberately swaps one expert weight for a router weight.

```python
expected = {
    f"layer.{layer}.expert.{expert}.{projection}.weight"
    for layer in range(2)
    for expert in range(3)
    for projection in ("gate", "up", "down")
}
selected = expected.copy()
selected.remove("layer.1.expert.0.up.weight")
selected.add("layer.1.router.weight")

assert len(selected) == len(expected) == 18
print("Missing", expected - selected)
print("Unexpected", selected - expected)
```

The counts agree even though two decisions were wrong. In a real model, one physical tensor may contain many experts or both the gate and up projections. Compare the logical names after resolving that layout. Preserve the mapping to the original shard keys for export.

## Read the format as a set of decisions

1. **Source encoding** — Identify already packed tensors and their scales before doing any conversion.
2. **Weight type** — INT4 and E2M1 both occupy four bits. They assign different values to the same code.
3. **Scale granularity** — For a 4,096-element row, groups of 128 need 32 scales. Groups of 32 need 128 scales. Each choice changes the storage budget.
4. **Activation policy** — Keeping an input in BF16 and dynamically casting it to FP8 are separate experiments even if the stored weights are identical.

## Try the public model configurations

The [model guide](../models/README.md) walks through four different checks using the published DeepSeek, GLM, Kimi and MiniMax configurations. Start with a local JSON file. Once you know the intended scope, inspect the matching tensor headers, verify the packed shapes and reload with the intended runtime.

[Next · AWQ and GPTQ](06-awq-gptq.md) · [Guide](../README.md)
