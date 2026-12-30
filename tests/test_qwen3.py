"""Small control cases for the optional Qwen run. No model download in unit tests."""

import importlib.util
import unittest

TORCH = importlib.util.find_spec("torch") is not None
ARCHIVE = TORCH and importlib.util.find_spec("safetensors") is not None
if TORCH:
    import torch


@unittest.skipUnless(TORCH, "optional PyTorch quantization controls")
class QuantizerTest(unittest.TestCase):
    def setUp(self):
        from quantlab.qwen3 import quantize

        self.q = quantize

    def test_nibbles_and_signed_zeros(self):
        q = self.q
        codes = torch.tensor([[-7, 7, -1, 0, 2, 3]], dtype=torch.int8)
        actual = q.pack(codes)
        self.assertEqual(actual.tolist(), [[0x1F, 0x78, 0xAB]])
        self.assertTrue(torch.equal(q.unpack(actual), codes))
        for invalid in (-8, 8):
            with self.assertRaises(ValueError):
                q.pack(torch.tensor([[invalid, 0]], dtype=torch.int8))
        with self.assertRaises(ValueError):
            q.pack(codes[:, :5])

    def test_same_matrix_and_different_scale_coverage(self):
        w = torch.zeros((2, 256))
        w[0, 0], w[0, 128], w[1, 0] = 127, 7, 0.125
        q = self.q
        v1 = q.rtn(w, "V1")
        v2 = q.rtn(w, "V2")
        v3 = q.rtn(w, "V3")
        self.assertEqual([p["scales"].numel() for p in (v1, v2, v3)], [1, 2, 4])
        self.assertEqual(q.decode(v1)[1, 0], 0)
        self.assertEqual(q.decode(v2)[1, 0], 0.125)
        self.assertEqual(q.decode(v3)[0, 128], 7)
        self.assertTrue(torch.isfinite(q.decode(v3)).all())
        self.assertEqual(v3["codes"].numel(), 256)

    def test_identity_curvature_gptq_and_ties(self):
        w = torch.zeros(3, 128)
        w[:, :6] = torch.tensor([-7, -2.5, -1.5, 0.5, 1.5, 7])
        src = self.q.rtn(w, "V3")
        got = self.q.gptq(w, torch.eye(128), src["scales"])
        self.assertTrue(torch.equal(got["codes"], src["codes"]))
        self.assertEqual(self.q.decode(got)[0, :6].tolist(), [-7, -2, -2, 0, 2, 7])

    def test_compensation_moves_error_into_a_correlated_column(self):
        w = torch.zeros((1, 128))
        w[0, :3] = torch.tensor([0.49, 0.49, 7.0])
        h = torch.eye(128)
        h[0, 1] = h[1, 0] = 0.999
        ref = self.q.rtn(w, "V3")
        got = self.q.gptq(w, h, ref["scales"])
        self.assertEqual(self.q.decode(ref)[0, :2].tolist(), [0.0, 0.0])
        self.assertEqual(self.q.decode(got)[0, :2].tolist(), [0.0, 1.0])

    def test_clip_reduces_error_for_a_silent_outlier(self):
        w = torch.full((2, 128), 0.6)
        w[:, 0] = 14
        x = torch.eye(128)
        x[0, 0] = 0
        original = w.clone()
        v = self.q.fit(w, x)
        self.assertEqual(set(v), {"V1", "V2", "V3", "V4", "V5", "V6"})

        def residual(tag):
            y = self.q.decode(v[tag]).float()
            return torch.linalg.norm(x @ (y - w).T).item()

        self.assertLess(residual("V4"), residual("V3"))
        self.assertLessEqual(residual("V5"), residual("V4"))
        self.assertTrue(torch.equal(w, original))
        self.assertEqual(v["V5"]["gain"].numel(), 128)
        self.assertTrue(torch.equal(v["V3"]["scales"], v["V6"]["scales"]))

    def test_activation_search_preserves_nonuniform_scales(self):
        x = torch.eye(128)
        x[0, 0] = 64.0
        w = torch.ones(4, 128)
        w[:, 0] = 0.0625
        self.assertGreater(self.q.fit(w, x)["V5"]["gain"][0].item(), 1.0)


class WindowTests(unittest.TestCase):
    def test_no_overlap_or_truncated_tail(self):
        from quantlab.qwen3.inputs import windows, calibration_starts

        self.assertEqual(list(windows(10, 4)), [(0, 4), (4, 8), (8, 10)])
        self.assertEqual(list(windows(9, 4)), [(0, 4), (4, 8)])
        self.assertEqual(sum(b - a - 1 for a, b in windows(299078, 512)), 298493)
        starts = calibration_starts(2518423)
        self.assertEqual(len(starts), 32)
        self.assertTrue(all(a + 256 <= b for a, b in zip(starts, starts[1:])))
        self.assertTrue(0 <= starts[0] and starts[-1] + 256 <= 2518423)
        with self.assertRaises(ValueError):
            calibration_starts(100)


@unittest.skipUnless(ARCHIVE, "optional PyTorch and Safetensors reload controls")
class ArchiveTests(unittest.TestCase):
    def setUp(self):
        from quantlab.qwen3 import archive

        self.archive = archive

    def test_tie_once_and_count_every_projection(self):
        from quantlab.qwen3 import archive as a

        self.assertEqual(len(a.TARGETS), 196)
        self.assertEqual(sum(n * k for n, k in a.TARGETS.values()), 440401920)
        self.assertEqual(a.TARGETS["model.layers.27.mlp.down_proj"], (1024, 3072))
        self.assertEqual(a.TARGETS["model.layers.0.self_attn.o_proj"], (1024, 2048))
        self.assertNotIn("lm_head", a.TARGETS)
        emb = torch.zeros(5, 3)
        weights = {"model.embed_tokens.weight": emb, "lm_head.weight": emb.clone()}
        unique = a.deduplicate(weights)
        self.assertEqual(list(unique), ["model.embed_tokens.weight"])
        weights["lm_head.weight"][1, 2] = 1
        with self.assertRaises(ValueError):
            a.deduplicate(weights)

    def test_storage_identity_and_corruption(self):
        from pathlib import Path
        import tempfile
        from safetensors.torch import load_file, save_file
        from quantlab.qwen3.quantize import rtn, decode

        a = self.archive
        w = torch.tensor([[-7.0, 1.0, 0.0, 7.0] * 32]).bfloat16()
        record = rtn(w.float(), "V3")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            save_file(record, path)
            loaded = load_file(path)
            a.check_record(loaded, "V3", (1, 128))
            self.assertEqual(a.tensor_digest(decode(loaded)), a.tensor_digest(w))
            self.assertEqual(sum(v.nbytes for v in loaded.values()), 66)
            loaded["codes"][0, 0] ^= 1
            self.assertNotEqual(a.tensor_digest(decode(loaded)), a.tensor_digest(w))
            for bad in (
                dict(record, scales=torch.zeros_like(record["scales"])),
                dict(record, gain=w),
                dict(record, codes=record["codes"][:, :1]),
                dict(record, codes=torch.zeros_like(record["codes"])),
            ):
                with self.assertRaises(ValueError):
                    a.check_record(bad, "V3", (1, 128))


class PipelineCLI(unittest.TestCase):
    def test_offline_checks_do_not_accept_unverified_inputs(self):
        import subprocess
        import sys
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "quantlab.qwen3",
                    "build",
                    "--inputs",
                    root,
                    "--out",
                    root,
                ],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing or changed input", result.stderr)


@unittest.skipUnless(TORCH, "optional scoring checks")
class ScoringTests(unittest.TestCase):
    def test_next_token_loss_correctness_and_agreement_are_distinct(self):
        import math
        from quantlab.qwen3.score import measure_logits

        z = torch.tensor([[[math.log(3), 0.0], [0.0, math.log(3)]]])
        y = torch.tensor([[0, 0]])
        loss, correct, predictions = measure_logits(z, y)
        self.assertAlmostEqual(loss.item(), -math.log(0.75 * 0.25), places=6)
        self.assertEqual(correct.tolist(), [1])
        self.assertEqual(predictions.tolist(), [[0, 1]])
        self.assertEqual((predictions == predictions).sum().item(), 2)

    def test_native_buffer_layout_uses_the_correct_group_axis(self):
        from quantlab.qwen3.native import scale_pairs

        s = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.bfloat16)
        pairs = scale_pairs(s)
        self.assertTrue(pairs.is_contiguous())
        self.assertEqual(
            pairs.tolist(),
            [
                [[1.0, 0.0], [3.0, 0.0], [5.0, 0.0]],
                [[2.0, 0.0], [4.0, 0.0], [6.0, 0.0]],
            ],
        )

    @unittest.skipUnless(
        TORCH and torch.__version__.startswith("2.6.0+") and torch.cuda.is_available(),
        "optional PyTorch 2.6 CUDA projection",
    )
    def test_native_int4_reconstruction_and_two_batch_sizes(self):
        from quantlab.qwen3.native import Packed
        from quantlab.qwen3.quantize import rtn, decode

        weight = (
            torch.arange(256 * 256, device="cuda").reshape(256, 256) % 15 - 7
        ).float()
        weight[:, 128:] *= 2
        w = rtn(weight, "V3")
        decoded = decode(w)
        mod = Packed(w)
        ident = torch.eye(256, dtype=torch.bfloat16, device="cuda")
        self.assertTrue(torch.equal(mod(ident), decoded.T))
        for m in (1, 128):
            self.assertTrue(torch.equal(mod(ident[:m].unsqueeze(0))[0], decoded.T[:m]))


class ScoreProtocol(unittest.TestCase):
    def test_weight_unequal_windows_by_targets(self):
        import math
        from quantlab.qwen3.report import summarize

        samples = [
            dict(targets=3, nll_sum=3.0, hits=3, agrees=2),
            dict(targets=1, nll_sum=4.0, hits=0, agrees=0),
        ]
        result = summarize(samples)
        self.assertEqual(result["nll"], 1.75)
        self.assertAlmostEqual(result["ppl"], math.exp(1.75))
        self.assertEqual(result["hit_rate"], 0.75)
        self.assertEqual(result["agreement"], 0.50)

    def test_storage_rejects_fake_savings_from_counting_the_tied_head_twice(self):
        from quantlab.qwen3 import report

        row = dict(
            version="V0",
            payload_B=1192099840,
            header_B=35224,
            weights_B=1192135064,
            package_B=1203568370,
        )
        report.check_storage(row)
        duplicate = 151936 * 1024 * 2
        for bad in (
            dict(
                row,
                **{
                    k: row[k] + duplicate
                    for k in ("payload_B", "weights_B", "package_B")
                },
            ),
            dict(row, package_B=row["weights_B"]),
            dict(row, header_B=0),
        ):
            with self.assertRaises(ValueError):
                report.check_storage(bad)

    def test_bad_window_ledger_is_not_a_benchmark(self):
        from quantlab.qwen3 import report

        sample = dict(
            version="V0",
            window="0",
            targets="511",
            nll_sum="4",
            hits="17",
            agrees="511",
            v6_agrees="",
        )
        dataset = [dict(sample, window=str(i)) for i in range(584)]
        dataset.append(dict(sample, window="584", targets="69", agrees="69"))
        report.check_windows(dataset, "V0")
        for wrong in (
            dict(sample, hits=512),
            dict(sample, agrees=510),
            dict(sample, nll_sum="nan"),
            dict(sample, version="V2"),
            dict(sample, window=1),
            dict(sample, v6_agrees=3),
        ):
            with self.assertRaises(ValueError):
                report.check_windows([wrong, *dataset[1:]], "V0")
        with self.assertRaises(ValueError):
            report.check_windows(dataset[:-1], "V0")

    def test_protocol_rejects_a_different_calibration_or_cpu_path(self):
        from quantlab.qwen3 import report

        config = report.protocol("NVIDIA RTX 5880 Ada Generation", "580.95.05")
        report.validate_protocol(config)
        for key, val in (
            ("calibration_windows", 8),
            ("context", 128),
            ("activation", "fp16"),
            ("backend", "cpu"),
            ("timestamp", "hidden"),
            ("driver", "invalid"),
        ):
            with self.assertRaises(ValueError):
                report.validate_protocol(dict(config, **{key: val}))


class ReplayTests(unittest.TestCase):
    def test_quality_archive_and_changed_ids(self):
        import shutil
        import tempfile
        from pathlib import Path
        from quantlab.audit import read_json, write_json, save_manifest
        from quantlab.qwen3 import CASE, report

        src = CASE / "quality"
        results = report.audit(src)
        self.assertEqual(results["V8"]["differences"], 6218)
        self.assertEqual(results["V6"]["targets"], 298493)
        self.assertEqual(results["V8"]["package_B"], results["V6"]["package_B"])
        self.assertAlmostEqual(results["V0"]["ppl"], 28.643725, places=5)
        with tempfile.TemporaryDirectory() as temp:
            dst = shutil.copytree(src, Path(temp) / "quality")
            ids = read_json(dst / "inputs.json")
            ids["test"] = "a" * 64
            write_json(dst / "inputs.json", ids)
            with self.assertRaisesRegex(ValueError, "changed file"):
                report.audit(dst)
            save_manifest(
                dst, read_json(src / "manifest.json")["protocol"], report.EVIDENCE
            )
            with self.assertRaisesRegex(ValueError, "token fingerprints"):
                report.audit(dst)

    @unittest.skipUnless(ARCHIVE, "optional Safetensors inventory check")
    def test_verify_bytes_from_reopened_package(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from quantlab.qwen3 import archive

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in archive.AUX:
                (root / name).write_bytes(b"{}")
            data = {"x": torch.ones(3)}
            folder = root / "V0"
            saved = archive.save_package(folder, root, "V0", data)
            archive.verify_storage(folder, "V0", data, saved)
            with self.assertRaises(ValueError):
                archive.verify_storage(
                    folder, "V0", data, dict(saved, package_B=saved["package_B"] - 1)
                )
            (folder / ".extra").write_bytes(b"")
            with self.assertRaises(ValueError):
                archive.verify_storage(folder, "V0", data, saved)


class LayerDiagnostics(unittest.TestCase):
    def test_target_sweep_and_paired_counts(self):
        from quantlab.qwen3 import TARGETS, VERSIONS, layers

        data = [
            dict(
                projection=name,
                version=v,
                weights=0.1,
                outputs=0.3 if v == "V4" else 0.2,
            )
            for name in TARGETS
            for v in VERSIONS[1:]
        ]
        layers.verify(data)
        self.assertEqual(layers.wins(data, "V5", "V4"), (196, 0, 0))
        self.assertEqual(layers.wins(data, "V6", "V3"), (0, 196, 0))
        for bad in (
            data[:-1],
            [data[1], *data[1:]],
            [dict(data[0], outputs="inf"), *data[1:]],
        ):
            with self.assertRaises(ValueError):
                layers.verify(bad)

    @unittest.skipUnless(TORCH, "optional Torch residual")
    def test_null_direction_has_weight_error_but_no_output_error(self):
        from quantlab.qwen3.layers import residual

        x = torch.tensor([[2.0, 2.0], [-1.0, -1.0]])
        w = torch.tensor([[0.0, 1.0]])
        got = residual(w, torch.tensor([[1.0, 0.0]]), x)
        self.assertAlmostEqual(got["weights"], 2**0.5, places=6)
        self.assertEqual(got["outputs"], 0.0)
        self.assertEqual(residual(w, w, x), {"weights": 0.0, "outputs": 0.0})


class DownloadTests(unittest.TestCase):
    def test_mirror_changes_only_the_origin_and_cannot_override_checksums(self):
        import io
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from quantlab.qwen3 import inputs as src

        for file in src.FILES:
            self.assertEqual(
                src.url(file, "https://mirror.example/"),
                src.url(file).replace("huggingface.co", "mirror.example"),
            )
        for bad in (
            "file:///assets",
            "http://mirror.example",
            "https://mirror.example/?q=x",
            "https://mirror.example/nested",
            "https://user@mirror.example",
        ):
            with self.assertRaises(ValueError):
                src.url("model/config.json", bad)
        with (
            tempfile.TemporaryDirectory() as path,
            patch.object(
                src.urllib.request, "urlopen", return_value=io.BytesIO(b"wrong")
            ),
        ):
            with self.assertRaisesRegex(ValueError, "unexpected download"):
                src.verify_inputs(
                    Path(path), download=True, endpoint="https://mirror.example"
                )
            self.assertFalse((Path(path) / "model/config.json").exists())
