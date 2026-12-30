import math
import unittest

from quantlab.cases.common import project, vectors
from quantlab.formats import encode
from quantlab.mxfp4_boundary import (
    BLOCK,
    FOCUS,
    covering_byte,
    differences,
    output_error,
    recode_block,
)


class BoundaryTests(unittest.TestCase):
    def test_endpoints_and_zero(self):
        self.assertEqual(covering_byte(0), 127)
        for byte in (1, 124, 128, 253):
            peak = math.ldexp(6.0, byte - 127)
            self.assertEqual(covering_byte(math.nextafter(peak, 0)), byte)
            self.assertEqual(covering_byte(peak), byte)
            self.assertEqual(covering_byte(math.nextafter(peak, math.inf)), byte + 1)
        for bad in (-1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                covering_byte(bad)

    def test_single_block_intervention(self):
        tile, inputs = vectors(11, 128, 128), vectors(13, 8, 128)
        flat = [x for row in tile for x in row]
        ref = encode(flat, "mxfp4")
        start = FOCUS * BLOCK
        self.assertEqual(max(map(abs, flat[start : start + BLOCK])), 0.75)
        self.assertEqual(ref.scales[FOCUS], 124)
        self.assertEqual(recode_block(ref, flat, FOCUS, 124), ref)
        trial = recode_block(ref, flat, FOCUS, 125)
        self.assertEqual(differences(ref, trial), (1, 15, 26))
        self.assertEqual(trial.data[: start // 2], ref.data[: start // 2])
        end = (start + BLOCK) // 2
        self.assertEqual(trial.data[end:], ref.data[end:])
        self.assertEqual(ref.size(), trial.size())
        self.assertEqual(ref.decode()[start : start + 2], [0.125, 0.1875])
        self.assertEqual(trial.decode()[start : start + 2], [0.125, 0.125])
        baseline = project(tile, inputs)
        self.assertAlmostEqual(output_error(ref, inputs, baseline), 15.95559, places=5)
        self.assertAlmostEqual(
            output_error(trial, inputs, baseline), 15.99234, places=5
        )
