"""Pack two signed INT4 values per byte, low four bits first."""

from collections.abc import Iterable


def pack_int4(values: Iterable[int]) -> bytes:
    """Pack a flat sequence in order, padding the last byte with zeros if needed."""
    packed = bytearray()
    for index, value in enumerate(values):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"Value at index {index} must be an integer")
        if not -8 <= value <= 7:
            raise ValueError(f"Value at index {index} must be in [-8, 7]")

        code = value & 0x0F  # Keep the low four bits.
        if index % 2 == 0:
            packed.append(code)
        else:
            packed[-1] |= code << 4
    return bytes(packed)


def unpack_int4(data: bytes, count: int) -> list[int]:
    """Check the byte length and padding, then decode count signed values."""
    if not isinstance(data, bytes):
        raise TypeError("data must be a bytes object")
    if not isinstance(count, int) or isinstance(count, bool):
        raise TypeError("count must be an integer")
    if count < 0:
        raise ValueError("count must be nonnegative")
    if len(data) != (count + 1) // 2:
        raise ValueError("Byte length does not match count")
    if count % 2 and data[-1] >> 4:
        raise ValueError("The four padding bits must be zero")

    values = []
    for index in range(count):
        byte = data[index // 2]
        code = byte & 0x0F if index % 2 == 0 else byte >> 4
        values.append(code if code < 8 else code - 16)
    return values
