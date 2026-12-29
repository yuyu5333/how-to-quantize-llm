# Can a closer vector give a worse sum?

**Synthetic example.** Suppose a program needs only the sum of four weights. You can reduce the error in the weights themselves and still get a worse answer.

Run `python3 -m quantlab.synthetic` from the repository root and look at the second table. The [example](../quantlab/synthetic.py) encodes each group in INT4, then decodes the stored bytes before adding.

## Predict the sum

Start with `[7, 0.25, 1.75, 1]`. The sum is **10**. Compare two ways to store it.

- **One group of four.** The scale is 1. The middle values round to 0 and 2.
- **Two groups of two.** The scales are 1 and 0.25. The second group now represents 1.75 and 1 exactly.

| Group size | Decoded vector | Sum of squared errors | Sum | Absolute error in sum |
| ---: | --- | ---: | ---: | ---: |
| 4 | `[7, 0, 2, 1]` | 0.125 | 10 | **0** |
| 2 | `[7, 0, 1.75, 1]` | **0.0625** | 9.75 | 0.25 |

## Find the cancellation

With one group the middle errors are −0.25 and +0.25. Squaring them gives two positive contributions of 0.0625 each. Adding the signed errors gives zero.

With two groups the positive error disappears. The squared error halves, but the remaining −0.25 passes straight through to the sum. When comparing encodings, check the operation that uses the weights.

**Try a different operation.** Subtract the third value from the second. The exact difference is −1.5. Which encoding gets closer?

[Back to the guide](../README.md)
