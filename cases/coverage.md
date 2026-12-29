# Which layer gets the extra scales?

**Synthetic example.** You have 47 bytes for two linear layers. Both use INT4 weights and FP16 scales. Which layer should get smaller groups?

Run both examples from the repository root with `python3 -m quantlab.synthetic`. The [code](../quantlab/synthetic.py) measures the lengths of the packed weight and scale buffers. The budget excludes headers and temporary values.

## Work out the reference

The input is six ones. Layer A has six identical rows so you only need to calculate one dot product. We store each row separately. Layer B combines the six outputs into one number.

```text
A, each row    [7, -7, 1, 3.5,  1.5,  0]    sum = 6
B, single row  [7, -1, 1, 1.75, 0.75, 0]    sum = 9.5
```

A produces six copies of 6. The reference output is **6 × 9.5 = 57**.

## Spend the budget

Each row needs three bytes for six INT4 codes. One FP16 scale adds two bytes. Seven rows therefore cost `7 × (3 + 2) = 35` bytes. Splitting a row into two groups of three adds one more scale. That costs 12 extra bytes for A or two for B.

| Group A | Group B | Bytes | Output | Absolute error | Fits? |
| ---: | ---: | ---: | ---: | ---: | --- |
| 6 | 6 | 35 | 70 | 13 | Yes |
| 3 | 6 | 47 | 60 | **3** | Yes |
| 6 | 3 | 37 | 66.5 | 9.5 | Yes |
| 3 | 3 | 49 | 57 | 0 | No |

With one scale per row, both scales equal 1. Rounding ties to even sends 3.5 to 4 and 1.5 to 2, so A's row sum becomes 7. B's row sum becomes 10. Their product is 70.

Splitting A gives its last three weights a scale of `3.5 / 7 = 0.5`, restoring the exact row. B still sums to 10, so the output is 60. **Spend the spare bytes on A** for the smallest error among these four choices that fit.

Try lowering the budget to 40 bytes. Which row of the table wins now?

[Back to the guide](../README.md)
