import unittest

from quantlab.linear import dot, encode, quantize_group


class LinearTests(unittest.TestCase):
    def test_readme_example(self):
        x = [1, -1, 1, 1, 0, 0, 0, 0]
        w = [0.125, -0.25, 0.375, 0.4375, 0.5, -0.25, 0, 8]
        self.assertEqual(dot(x, w), 1.1875)
        for bits, group, size, expected in [
            (8, 8, 10, 1.1968),
            (4, 8, 6, 0),
            (4, 4, 8, 1.1875),
            (4, 2, 12, 1.2053),
        ]:
            row = encode(w, bits, group)
            self.assertEqual(len(row.weights) + len(row.scales), size)
            self.assertEqual(round(dot(x, row.decode()), 4), expected)

    def test_zero_group_and_partial_tail(self):
        row = encode([0, 0, 0, 0, 7], 4, 4)
        self.assertEqual(row.decode(), [0, 0, 0, 0, 7])
        self.assertEqual(row.weights, bytes.fromhex("00 00 07"))
        self.assertEqual(quantize_group([2**-24], 4), ([1], 2**-24))

    def test_signed_int8_and_ties(self):
        self.assertEqual(encode([-127, -2.5, 1.5, 0], 8, 4).decode(), [-127, -2, 2, 0])

    def test_invalid_input(self):
        for w, bits, group in [
            ([], 4, 4),
            ([1], 4, 0),
            ([1], 5, 1),
            ([float("nan")], 8, 2),
        ]:
            with self.assertRaises(ValueError):
                encode(w, bits, group)
        with self.assertRaises(ValueError):
            dot([1], [1, 2])
