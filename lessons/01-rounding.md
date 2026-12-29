# 01 · How can a weight multiplied by zero erase an output?

A linear layer stores a matrix with one row per output channel. For one token and one row we only need a dot product. Leave out the bias and use these eight entries.

```text
x = [    1,    -1,     1,      1,   0,     0, 0, 0]
w = [0.125, -0.25, 0.375, 0.4375, 0.5, -0.25, 0, 8]
```

The last four products vanish. The others sum to **1.1875**. Run `python3 -m quantlab` from the repository root. The INT4 row produces **0**. How did the 8 at the end matter?

## One scale for the row

For a symmetric signed representation we use the same number of positive and negative codes. Pick a limit of 127 for INT8 or 7 for INT4. Divide the largest absolute weight by that limit to get a step size called the *scale*.

```python
from quantlab.linear import quantize_group

codes, scale = quantize_group([0.125, -0.25, 0.375, 0.4375, 0.5, -0.25, 0, 8], 4)
print(scale)                     # 1.142578125
print(codes)                     # [0, 0, 0, 0, 0, 0, 0, 7]
print([q * scale for q in codes])
```

The exact ratio is 8/7. Storing the scale in FP16 changes it slightly. We divide each weight by the stored scale, round to the nearest integer with ties to even, then clip to the allowed range. Weights with magnitude below half a step, about 0.5713, all map to zero. **An input of zero removes a product from the sum, but the corresponding weight still sets the scale.**

INT8 gives smaller steps. Its first four codes are `[2, -4, 6, 7]`. The reconstructed output is about 1.1968. The [reference implementation](../quantlab/linear.py) uses Python floats for accumulation and encodes the stored weights and scales as bytes. An all-zero group gets scale 1 and zero codes so division stays defined.

## Change one thing

Run `python3 -m quantlab --outlier 1`. Predict the FP16 and INT4 outputs before looking. The reference stays at 1.1875 because the last input is zero. With a step close to 1/7, the first four values now survive. Their codes give a dot product of nine steps, about 1.2854.

[Next · Spend two bytes on a second scale](02-grouping.md) · [Guide](../README.md)
