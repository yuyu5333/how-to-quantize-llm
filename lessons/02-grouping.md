# 02 · What does a second scale buy?

Split the [eight weights](01-rounding.md) along the input dimension, also called K. Keep four bits per weight. Only the scale boundaries change.

| Input columns | Weights | FP16 scale | INT4 codes |
| --- | --- | ---: | --- |
| 0–3 | 0.125, −0.25, 0.375, 0.4375 | 0.0625 | 2, −4, 6, 7 |
| 4–7 | 0.5, −0.25, 0, 8 | 1.142578125 | 0, 0, 0, 7 |

Now the first four products sum to `(2 + 4 + 6 + 7) × 0.0625 = 1.1875`. The output is exact for this input, although several weights still differ from their originals. Try `python3 -m quantlab --last-input 1` to make the final weight count. The stored scale reconstructs 8 as 7.998046875.

## Count bytes before choosing a group size

Run the following from the repository root.

```python
from quantlab.linear import encode

w = [0.125, -0.25, 0.375, 0.4375, 0.5, -0.25, 0, 8]
for group_size in [8, 4, 2, 1]:
    row = encode(w, bits=4, group_size=group_size)
    print(group_size, len(row.weights), len(row.scales), row.decode())
```

| Group size | Code bytes | Scale bytes | Total |
| ---: | ---: | ---: | ---: |
| 8 | 4 | 2 | 6 |
| 4 | 4 | 4 | 8 |
| 2 | 4 | 8 | 12 |
| 1 | 4 | 16 | 20 |

At group size one, the encoded row is larger than its 16-byte FP16 source. Smaller groups can even **increase** output error on this example. With a group of two, the first scale is approximately 0.25/7, so 0.125 no longer lies on a grid point.

For an aligned row with group size G and one FP16 scale per group, storage averages `4 + 16/G` bits per weight. At G = 128 that gives 4.125 bits. For an odd width or partial group, count actual bytes and round up the number of groups per row. Layouts that pad each row can take more space than a flattened stream.

The [Qwen package breakdown](../cases/qwen-27b/README.md) uses a different scale format and also counts untouched BF16 parameters, headers and other files.

[Next · Follow error through the input](03-activations.md) · [Guide](../README.md)
