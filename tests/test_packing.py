import unittest

from quantlab.packing import pack_int4, unpack_int4


class PackingTests(unittest.TestCase):
    def test_known_bytes(self):
        for values, hex_data in [
            ([], ""),
            ([-8, 7], "78"),
            ([7, -8], "87"),
            ([-3, 5, -1], "5d 0f"),
            ([-3, 5, -1, 2, 0, 7], "5d 2f 70"),
        ]:
            with self.subTest(values=values):
                data = bytes.fromhex(hex_data)
                self.assertEqual(pack_int4(iter(values)), data)
                self.assertEqual(unpack_int4(data, len(values)), values)

    def test_round_trip_all_pairs(self):
        for first in range(-8, 8):
            for second in range(-8, 8):
                pair = [first, second]
                self.assertEqual(unpack_int4(pack_int4(pair), 2), pair)

    def test_zero_padding_needs_count(self):
        data = pack_int4([-1])
        self.assertEqual(data, pack_int4([-1, 0]))
        self.assertEqual(unpack_int4(data, 1), [-1])
        self.assertEqual(unpack_int4(data, 2), [-1, 0])

    def test_invalid_values(self):
        for value in (-9, 8):
            with self.assertRaises(ValueError):
                pack_int4([0, value])
        for value in (1.0, "2", True):
            with self.assertRaises(TypeError):
                pack_int4([value])

    def test_invalid_count_or_length(self):
        for count in (1.0, "2", True):
            with self.assertRaises(TypeError):
                unpack_int4(b"\x00", count)
        for data, count in [(b"", -1), (b"", 1), (b"\x00", 0), (b"\x00", 3)]:
            with self.assertRaises(ValueError):
                unpack_int4(data, count)

    def test_invalid_data_or_padding(self):
        with self.assertRaises(TypeError):
            unpack_int4("5d", 2)
        with self.assertRaises(ValueError):
            unpack_int4(bytes.fromhex("5d 1f"), 3)
