# MiniMax-M3 · What does FP8 change after INT4?

With the synthetic expert bank already in INT4, switching a single input from FP16 to FP8 cuts its encoded size from **256 to 132 bytes**. The bank stays at **36,864 bytes**. Holding the route fixed lets us measure how much the activation change affects the output.

![Four weight and input precision combinations on identical synthetic routes](comparison.svg)

## Separate stored experts from active experts

The [pinned MiniMax-M3 configuration](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe/config.json) has a list under `text_config.moe_layer_freq`. Counting its ones gives 57 routed layers out of 60. Each layer has 128 local experts and selects four for a token. The logical inventory contains `57 × 128 = 7,296` routed expert instances. A token visiting all those layers selects `57 × 4 = 228` instances.

The experiment models one bank of 128 small linear projections. The full bank determines its stored weight bytes. A single probe touches four entries, even though the other 124 must still be available for different probes.

## Run a two-by-two comparison

```bash
python3 -m quantlab.cases minimax --check
```

Each [synthetic projection](../../quantlab/cases/minimax.py) has four output rows and 128 inputs. Seeds 1000 through 1127 generate the bank. Seed 31 generates 32 inputs. Probe `i` selects experts `4i` through `4i + 3`, with coefficients 0.4, 0.3, 0.2 and 0.1 in that order. Every expert participates once. The assignment stays identical across all four paths.

| Weights / inputs | Bank bytes | Input bytes | Mix error (%) | Max abs |
| --- | ---: | ---: | ---: | ---: |
| FP16 / FP16 | 131,072 | 256 | 0.0000 | 0.0000 |
| FP16 / FP8 | 131,072 | 132 | 2.2282 | 0.0717 |
| INT4 / FP16 | 36,864 | 256 | 14.8380 | 0.5032 |
| INT4 / FP8 | 36,864 | 132 | 15.2997 | 0.5347 |

Each input is encoded once and shared across its four selected projections. We decode the weights and inputs, then compute dot products with Python floating-point accumulation. **Mix error** is the relative L2 error of all 128 mixed outputs, expressed as a percentage of the FP16 reference norm. **Max abs** gives the largest absolute difference in one output coordinate.

## Account for every byte

| Component | Arithmetic | Bytes |
| --- | --- | ---: |
| FP16 bank | 128 × 4 × 128 × 2 | 131,072 |
| INT4 codes | 128 × 4 × 128 ÷ 2 | 32,768 |
| FP16 weight scales | 128 × 4 × 4 groups × 2 | 4,096 |
| FP16 input | 128 × 2 | 256 |
| FP8 input | 128 E4M3 codes + one FP32 scale | 132 |

Weights use symmetric INT4 in groups of 32 along each input row. For FP8 inputs, divide the largest magnitude by 448 and store the result in FP32. An all-zero vector gets scale one. Test the boundary with a negative peak.

```python
from quantlab.cases.minimax import activation

restored, size = activation([-448.0, 0.0, 224.0])
assert restored == [-448.0, 0.0, 224.0]
assert size == 7
```

## Interpret the interaction

With FP16 weights, changing the inputs alone introduces 2.23% error. With INT4 weights, the change raises the error from 14.84% to 15.30%, a difference of about **0.46 percentage points**. Adding the two isolated error percentages would predict a different answer.

To see why, let `ΔW` and `Δx` be the changes introduced by the two encoders. Each selected projection changes by `ΔW x + W Δx + ΔW Δx`. The signed contributions can reinforce or cancel before the norm is computed. The last term appears only when both sides change.

A serving test should separately check whether the router chooses the same experts, then measure runtime, memory traffic and peak allocations. This exercise fixes the route by construction and counts logical payloads. It cannot predict routing accuracy, throughput, GPU memory or the effect on vision features.

[Public fields](source.json) · [Per-probe sums](observations.csv) · [Full results](results.csv) · [Activation lesson](../../lessons/03-activations.md) · [Guide](../../README.md)
