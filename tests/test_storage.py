import re
import unittest
from pathlib import Path

from quantlab import formats, linear, storage


class StorageTests(unittest.TestCase):
    def test_payloads_match_real_encoders(self):
        # The 32-value example is one tensor, including the NVFP4 global scale.
        for name in formats.COMPARISON:
            encoded = formats.encode(formats.EXAMPLE, name)
            self.assertEqual(
                storage.LAYOUTS[name].payload(1, 32),
                (len(encoded.data), len(encoded.scales) + len(encoded.global_bytes)),
            )
        for bits in (4, 8):
            row = linear.encode(formats.EXAMPLE * 8, bits, 32)
            self.assertEqual(
                storage.LAYOUTS[f"int{bits}"].payload(256, 256),
                (len(row.weights) * 256, len(row.scales) * 256),
            )
        for name in ("fp4", "fp8", "mxfp4", "mxfp8", "nvfp4"):
            self.assertIn(name, formats.COMPARISON)

    def test_shape_and_scale_sharing(self):
        fp8 = storage.LAYOUTS["fp8-2d"]
        self.assertIsNone(fp8.payload(64, 256))
        self.assertIsNone(fp8.payload(128, 129))
        self.assertEqual(fp8.payload(128, 256), (32768, 8))
        self.assertEqual(storage.LAYOUTS["fp8-tensor"].payload(128, 256), (32768, 4))
        self.assertEqual(storage.LAYOUTS["fp8-1d"].payload(256, 256), (65536, 512 * 4))
        self.assertEqual(storage.LAYOUTS["mxfp8"].payload(256, 256), (65536, 2048))
        self.assertEqual(storage.LAYOUTS["nvfp4"].payload(256, 256), (32768, 4096 + 4))
        with self.assertRaises(ValueError):
            fp8.payload(0, 128)

    def test_readme_compares_every_layout_with_bf16(self):
        guide = (Path(__file__).resolve().parents[1] / "README.md").read_text(
            encoding="utf-8"
        )
        table = guide.split("| Format | Element | Scale storage |")[1].split("\n\n")[0]
        rows = {}
        for line in table.splitlines()[2:]:
            cells = line.strip("|").replace("**", "").split("|")
            name = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", cells[0].strip())
            self.assertNotIn(name, rows)
            rows[name] = [item.strip().replace(",", "") for item in cells[-3:]]
        names = {
            "bf16": "BF16",
            "int8": "INT8",
            "int4": "INT4",
            "fp8": "FP8 (unscaled)",
            "fp8-tensor": "FP8 per tensor",
            "fp8-1d": "FP8 1D block",
            "fp8-2d": "FP8 2D block",
            "mxfp8": "MXFP8",
            "fp4": "Raw FP4",
            "mxfp4": "MXFP4",
            "nvfp4": "NVFP4",
        }
        self.assertEqual(set(rows), set(names.values()))
        self.assertEqual(names.keys(), storage.LAYOUTS.keys())
        for key, small, data, scales, total, _ in storage.comparison():
            with self.subTest(key=key):
                tiny, full, ratio = rows[names[key]]
                self.assertEqual(tiny, str(small) if small else "—")
                self.assertEqual(int(full), data + scales)
                self.assertEqual(total, int(full))
                self.assertAlmostEqual(
                    float(ratio.rstrip("%")),
                    100 * int(full) / (256 * 256 * 2),
                    places=4,
                )
