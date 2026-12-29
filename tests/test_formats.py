import math
import unittest
from dataclasses import replace

from quantlab.formats import (
    E2M1,
    E4M3,
    E5M2,
    EXAMPLE,
    FORMATS,
    decode_element,
    encode,
    mx_scale,
    nearest,
    reconstruction_error,
)


class FloatTests(unittest.TestCase):
    def test_fp4_clipping_control(self):
        for peak, count, clipped_sse in [(12, 4, 144.0), (6, 0, 0.0)]:
            values = EXAMPLE[:16] + [-0.5, 1.0, 3.0, peak] * 4
            row = encode(values, "fp4")
            clipped, outside, inside = reconstruction_error(values, row)
            self.assertEqual((clipped, outside, inside), (count, clipped_sse, 0.5625))
            self.assertEqual(
                outside + inside,
                sum((x - y) ** 2 for x, y in zip(values, row.decode())),
            )

    def test_clipping_uses_each_blocks_representable_range(self):
        # Negative overflow clips as well. Both finite endpoints fit exactly.
        values = [-512, -448, 448, 512]
        self.assertEqual(
            reconstruction_error(values, encode(values, "fp8")), (2, 8192, 0)
        )
        self.assertEqual(
            reconstruction_error(values, encode(values, "mxfp8")), (0, 0, 0)
        )
        values = [6.0] * 32 + [12.0]
        self.assertEqual(
            reconstruction_error(values, encode(values, "mxfp4")), (0, 0, 0)
        )
        self.assertEqual(
            reconstruction_error(EXAMPLE, encode(EXAMPLE, "nvfp4")), (0, 0, 1)
        )

    def test_positive_codebooks(self):
        self.assertEqual(E2M1, (0, 0.5, 1, 1.5, 2, 3, 4, 6))
        self.assertEqual((E4M3[1], E4M3[8], E4M3[-1]), (2**-9, 2**-6, 448))
        self.assertEqual((E5M2[1], E5M2[4], E5M2[-1]), (2**-16, 2**-14, 57344))

    def test_every_finite_element_round_trips_including_negative_zero(self):
        for grid, sign in [(E2M1, 8), (E4M3, 128), (E5M2, 128)]:
            for high_bit in (0, sign):
                for magnitude in range(len(grid)):
                    code = high_bit | magnitude
                    self.assertEqual(nearest(decode_element(code, grid), grid), code)

    def test_ties_round_to_even_and_finite_saturation(self):
        values = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 7]
        self.assertEqual(encode(values, "fp4").data, bytes.fromhex("20 42 64 76"))
        self.assertEqual(encode([-0.25], "fp4").data, b"\x08")
        self.assertEqual([nearest(x, E4M3) for x in (1.0625, 1.1875)], [56, 58])

    def test_plain_fp8_has_no_scale_or_padding(self):
        for kind, data in [("fp8", "20 38 b0"), ("fp8-e5m2", "30 3c b8")]:
            values = [0.125, 1.0, -0.5]
            row = encode(values, kind)
            self.assertEqual(row.data, bytes.fromhex(data))
            self.assertEqual((row.scales, row.global_bytes), (b"", b""))
            self.assertEqual(row.decode(), values)
        self.assertEqual(encode([512], "fp8").decode(), [448])
        block = encode([512], "mxfp8")
        self.assertEqual(block.steps(), [2.0])
        self.assertEqual(block.decode(), [512])

    def test_mx_scale_boundaries(self):
        for maximum in (6, 448, 57344):
            self.assertEqual(mx_scale(0, maximum), 127)
            self.assertEqual(mx_scale(1e-45, maximum), 0)
            self.assertEqual(mx_scale(1e50, maximum), 254)
            for exponent in range(-127, 128):
                self.assertEqual(
                    mx_scale(maximum * 2.0**exponent, maximum), exponent + 127
                )
        self.assertEqual(encode([12], "mxfp4").scales, b"\x80")
        self.assertEqual(encode([12.01], "mxfp4").scales, b"\x81")
        self.assertEqual(encode([480], "mxfp8").data[0], 0x77)
        with self.assertRaises(ValueError):
            replace(encode([1], "mxfp8"), scales=b"\xff").decode()

    def test_mxfp4_lesson_scale_and_rounding(self):
        block = EXAMPLE[:16] + [-0.5, 1.0, 3.0, 12.01] * 4
        covered = encode(block, "mxfp4")
        self.assertEqual(covered.steps(), [4.0])
        # At scale 4 the two midpoints round in opposite directions.
        self.assertEqual(covered.decode()[17:20], [0.0, 4.0, 12.0])

        # Change only the scale policy. The peak now saturates at +6.
        scale = 2 ** math.floor(math.log2(max(map(abs, block)))) / 4
        self.assertEqual(scale, 2.0)
        codes = [nearest(x / scale, E2M1) for x in block]
        aligned = [decode_element(code, E2M1) * scale for code in codes]
        self.assertEqual(aligned[17:20], [1.0, 3.0, 12.0])
        self.assertEqual(aligned, encode(EXAMPLE, "mxfp4").decode())

    def test_known_mx_values(self):
        for kind, values, data in [
            ("mxfp4", [6, -6, 1.5, -0.5], "f7 93"),
            ("mxfp8", [448, -448, 1, -0.5], "7e fe 38 b0"),
            ("mxfp8-e5m2", [57344, -57344, 1, -0.5], "7b fb 3c b8"),
        ]:
            row = encode(values, kind)
            self.assertEqual(row.scales, b"\x7f")
            self.assertTrue(row.data.startswith(bytes.fromhex(data)))
            self.assertEqual(row.decode(), values)

    def test_nvfp4_uses_rounded_local_scale_for_quantization(self):
        weights = [2688, -2688] + [0] * 14 + [6.375, 1.8125]
        row = encode(weights, "nvfp4")
        self.assertEqual(row.global_bytes.hex(), "0000803f")
        self.assertEqual(row.scales.hex(), "7e38")
        self.assertEqual((row.data[0], row.data[8]), (0xF7, 0x47))
        self.assertEqual(row.decode()[-2:], [6, 2])

    def test_example_payloads(self):
        for kind, size, scales in [
            ("fp4", 16, ""),
            ("fp8", 32, ""),
            ("fp8-e5m2", 32, ""),
            ("nvfp4", 22, "667e"),
            ("mxfp4", 17, "80"),
            ("mxfp8", 33, "7a"),
            ("mxfp8-e5m2", 33, "73"),
        ]:
            row = encode(EXAMPLE, kind)
            self.assertEqual((row.size(), row.scales.hex()), (size, scales))

    def test_zero_and_tail_blocks(self):
        for kind in FORMATS:
            self.assertEqual(encode([0.0] * 33, kind).decode(), [0.0] * 33)
            row = encode([1e-38] + [0.0] * 31 + [1e30], kind)
            self.assertEqual(len(row.decode()), 33)
            self.assertTrue(all(math.isfinite(x) for x in row.decode()))

    def test_invalid_inputs(self):
        for values in ([], [math.inf], [math.nan], [-math.inf]):
            with self.assertRaises(ValueError):
                encode(values, "mxfp4")
        with self.assertRaises(ValueError):
            encode([1.0], "other")
