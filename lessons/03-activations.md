# 03 · Which rounding error matters?

A weight error of 0.1 contributes 0.001 to a dot product when its input is 0.01. The same error contributes 10 when the input is 100. For a batch of token states X and a weight matrix W, the output error is `X (W − Ŵ)ᵀ`. Two rows with similar weight error can produce very different activations.

## Move range between the two operands

Divide each input channel by a positive scale and multiply the matching weight column by it. The floating-point products stay the same. The rounding grids change. This is the identity used by both [SmoothQuant](https://arxiv.org/abs/2211.10438) and [AWQ](https://arxiv.org/abs/2306.00978), with different criteria for selecting the scales.

```python
from quantlab.linear import dot, encode

x, w = [16.0, 1.0], [0.125, 1.0]
for s in (1, 2, 4, 8):
    balanced_x = [x[0] / s, x[1]]
    balanced_w = [w[0] * s, w[1]]
    assert dot(balanced_x, balanced_w) == dot(x, w) == 3
    rounded = encode(balanced_w, 4, 2).decode()
    print(s, rounded, dot(balanced_x, rounded))
```

At `s=1`, the first weight rounds to roughly 1/7. Its error is multiplied by 16. At `s=8`, both weights become 1 and land close to the top grid point. The example only rounds weights. An activation-quantized path must also round the new inputs before scoring a candidate.

## A W8A8 example

In a SmoothQuant pass, collect the peak absolute activation A for each input channel across calibration tokens, and the peak absolute weight B down the corresponding column. One balancing rule uses `s = A^α / B^(1−α)`. With α = 0.5, A = 64 and B = 0.25, the scale is 16. Both transformed peaks become 4. For an inactive channel we keep scale 1.

Fold the division into the preceding normalization when its output exclusively feeds compatible consumers. If Q, K and V share that output, all three must absorb the same column scaling. Check the full-precision block before rounding. A mismatch already present there points to a missing consumer, bias adjustment or incorrect axis.

For an integer W8A8 path, a common next step is to scale each weight row and each input token separately, accumulate integer products in INT32 and apply both scales to the output. The word “INT8” alone leaves those decisions open.

[Next · Pack signed codes](04-packing.md) · [Guide](../README.md)
