"""Small, reproducible experiments on the storage and error of one projection."""

from pathlib import Path

CASE = Path(__file__).resolve().parents[2] / "cases" / "extreme"
WIDTH = 256
SEEDS = (11, 23, 37)
# Each method has its own controls. Only codes and parameters needed at
# inference go into the saved tensors. Activations are a separate experiment.
EXPERIMENTS = {
    "baseline": ("bf16", "rtn3", "rtn2", "binary"),
    "gptq": ("gptq3",),
    "awq": ("awq3",),
    "aqlm": ("aqlm",),
    "quip": ("quip",),
    "e8": ("e8-initial", "e8-ste"),
    "bitnet": ("bitnet-initial", "bitnet-ste"),
    "qtea": ("qtea-base", "qtea"),
    "bwla": ("bwla-rotation", "bwla"),
    "nanoquant": ("nanoquant",),
    "shaman": ("shaman",),
}


def pack_trits(row):
    """Five balanced trits in a byte, first trit least significant."""
    result = bytearray((len(row) + 4) // 5)
    for i, x in enumerate(row):
        if x not in (-1, 0, 1):
            raise ValueError("expected a ternary weight")
        result[i // 5] += (int(x) + 1) * 3 ** (i % 5)
    return bytes(result)


def unpack_trits(data, count):
    if count < 0 or len(data) != (count + 4) // 5:
        raise ValueError("unexpected ternary length")
    out = []
    for value in data:
        for _ in range(min(5, count - len(out))):
            value, code = divmod(value, 3)
            out.append(code - 1)
        if value:
            raise ValueError("invalid trit code or nonzero padding")
    return out
