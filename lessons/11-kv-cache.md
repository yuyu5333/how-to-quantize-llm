# 11 · What grows after the weights fit?

Weights are shared across requests. Cached state grows as more tokens remain available to attention. Quantizing the weight matrix will not change the size of a cache row. This exercise accounts for a compressed multi-head latent attention (MLA) row using the [public KVBit layout](https://github.com/yuyu5333/kvbit).

## Account for one token in one layer

Take a 512-component latent payload plus a 64-component rotary position (RoPE) tail. Keep the tail in BF16. Apply a normalized Hadamard transform to the non-RoPE payload, then split it into eight groups of 64 values. Each group stores an FP16 minimum and range plus unsigned codes.

| Part | Original | Four-bit cache |
| --- | ---: | ---: |
| Latent payload | 512 × 2 = 1,024 B | 512 × 4 / 8 = 256 B |
| Group headers | 0 B | 8 × 4 = 32 B |
| RoPE tail | 128 B | 128 B |
| **Total** | **1,152 B** | **416 B** |

The logical row shrinks by **2.77×**. A different layout with 448 latent components needs only seven headers and 380 bytes at four bits. Quoting the ratio without the shape makes the two results easy to confuse.

```python
def row_bytes(payload, rope, bits):
    assert payload % 64 == 0
    return (payload * bits + 7) // 8 + (payload // 64) * 4 + 2 * rope

assert row_bytes(512, 64, 4) == 416
assert row_bytes(448, 64, 4) == 380
```

## Preserve what attention computes

A matching orthogonal transform on both the query and key preserves their dot product before rounding. If a latent value is read in that transformed basis, restore the output to the expected basis too. Check the transform alone, the packed round trip, the attention scores, and finally the attention outputs. A group with zero range can use all-zero codes and reconstruct its stored minimum.

This layout keeps one addressable row per token. It does not change the number of retained tokens. To estimate service memory, add page alignment, allocator overhead and unfilled slots. Measure end-to-end throughput separately, since decoding the packed rows adds work.

[Next · Pack a checkpoint tensor](12-checkpoint.md) · [Guide](../README.md)
