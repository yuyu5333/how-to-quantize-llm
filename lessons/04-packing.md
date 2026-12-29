# 04 · How do two INT4 weights fit in one byte?

Suppose quantization gives you `[-3, 5, -1]`. A Python list still holds references to integer objects. Let's pack those three values into two bytes and read them back.

## Work out the first byte by hand

A byte has eight bits. Each hexadecimal digit represents four of them. In this layout, **the first value goes on the right** (the low four bits) and the second goes on the left (the high four bits).

We use four-bit two's complement. To encode a negative value, add 16. To decode a code from 8 through 15, subtract 16.

| Value | Four bits | Hex digit | Position |
| --- | --- | --- | --- |
| -3 | `1101` | `d` (16 - 3 = 13) | Right half of byte 1 |
| 5 | `0101` | `5` | Left half of byte 1 |
| -1 | `1111` | `f` (16 - 1 = 15) | Right half of byte 2 |

Read the first byte from left to right and you get `0101 1101`, or `5d`. The last value has no partner, so we fill the upper half of its byte with zeros. The result is **`5d 0f`**.

Signed INT4 can represent `[-8, 7]`. Our symmetric quantizer uses `[-7, 7]` so it has the same number of positive and negative levels. The packer can still store `-8`.

## Try it in Python

Start `python3` in the repository root and run this example using [packing.py](../quantlab/packing.py).

```python
from quantlab.packing import pack_int4, unpack_int4

values = [-3, 5, -1]
data = pack_int4(values)
print(data.hex(" "))                   # 5d 0f
print(unpack_int4(data, len(values)))  # [-3, 5, -1]
print(unpack_int4(data, 4))            # [-3, 5, -1, 0]
```

Why does the last call work? A zero in the high four bits could be padding or a real weight. Use the original tensor shape to calculate the element count when unpacking.

Packing preserves every quantized integer exactly. Unpacking cannot recover the fractions lost to rounding during quantization.

## Exercise · Does each row need padding?

Flatten the rows `[-3, 5, -1]` and `[2, 0, 7]` into one sequence, in that order. What is the second byte? How many bytes do you need in total?

<details>
<summary>Show the answer</summary>

The last value of the first row (`-1`) shares a byte with the first value of the second row (`2`). Together they make `2f`. The full sequence takes three bytes, `5d 2f 70`. Packing each row separately would take two bytes per row, for a total of four.

In this layout, `N` integers take `(N + 1) // 2` bytes. Count group scales, tensor shapes and other metadata separately when estimating the model's size.

</details>

[Next · Data-free PTQ](05-data-free.md) · [Guide](../README.md)
