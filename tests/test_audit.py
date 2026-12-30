"""Check reader-visible audit failures without importing a GPU framework."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from quantlab import gguf


class TimingInput(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "timing.csv"
        self.lines = (gguf.CASE / "timing.csv").read_text(encoding="ascii").splitlines()

    def save(self, lines):
        self.path.write_text("\n".join(lines) + "\n", encoding="ascii")
        return self.path

    def test_whole_run_rejects_missing_and_duplicate_even_at_the_same_length(self):
        data = self.lines
        for altered in [data[:1], data[:-1], data + data[1:2], data[:-1] + data[1:2]]:
            with self.subTest(length=len(altered)), self.assertRaises(ValueError):
                list(gguf.timings(self.save(altered)))

    def test_reader_checks_keys_not_row_order(self):
        full = list(gguf.timings(self.save(self.lines[:1] + self.lines[:0:-1])))
        self.assertEqual(len(full), 38)
        self.assertEqual(
            {r[:2] for r in full},
            {(r[:2]) for r in gguf.timings(gguf.CASE / "timing.csv")},
        )
        for broken in ("made-up", " F16"):
            with self.assertRaises(ValueError):
                list(
                    gguf.timings(
                        self.save([s.replace("F16,", broken + ",") for s in self.lines])
                    )
                )

    def test_bad_sample_keys_and_lengths_fail(self):
        header, *body = self.lines
        for lines in (
            [header.replace("ns_1", "ns_8"), *body],
            [header.replace("ns_1", "ns_3"), *body],
            [header + ",more", *[r + ",1" for r in body]],
            [header, *body[:-1], body[-1] + ",2"],
            [header, *body[:-1], body[-1].rsplit(",", 1)[0]],
        ):
            with self.subTest(first=lines[0]), self.assertRaises(ValueError):
                list(gguf.timings(self.save(lines)))

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "quantlab.gguf", *map(str, args)],
            capture_output=True,
            text=True,
        )

    def test_explicit_partial_mode_still_checks_unique_valid_rows(self):
        path = self.save(self.lines[:2])
        bad = self.cli("--timing", path)
        self.assertNotEqual(bad.returncode, 0)
        self.assertEqual(bad.stdout, "")
        self.assertNotIn("Traceback", bad.stderr)
        good = self.cli("--timing", path, "--partial")
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertIn("F16", good.stdout)
        self.assertIn("partial", good.stdout.lower())
        for lines in (self.lines[:1], self.lines[:2] + self.lines[1:2]):
            self.assertNotEqual(
                self.cli("--timing", self.save(lines), "--partial").returncode, 0
            )
        self.assertNotEqual(self.cli("--partial").returncode, 0)
        self.assertNotEqual(
            self.cli(
                "--timing", self.save([s.replace("788581", "0") for s in self.lines])
            ).returncode,
            0,
        )


class ManifestTest(unittest.TestCase):
    def test_bundle_rejects_mismatched_settings_bytes_and_unknown_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            for name in ("timing.csv", "tensors.csv", "runs.csv", "q4k.json"):
                shutil.copy(gguf.CASE / name, folder / name)

            def check():
                return subprocess.run(
                    [sys.executable, "-m", "quantlab.gguf", "--audit", str(folder)],
                    capture_output=True,
                    text=True,
                )

            self.assertNotEqual(check().returncode, 0)
            manifest = gguf.CASE / "manifest.json"
            self.assertTrue(
                manifest.is_file(), "the published sweep needs its audited settings"
            )
            target = folder / "manifest.json"
            shutil.copy(manifest, target)
            result = check()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("266", result.stdout)
            for key, value in [
                ("offloaded_layers", 4),
                ("flash_attention", True),
                ("trials", 6),
                ("host", "do-not-export"),
                ("gpu", "not-a-gpu"),
                ("flash_attention", 0),
            ]:
                obj = json.loads(manifest.read_text(encoding="utf8"))
                obj["protocol"][key] = value
                target.write_text(json.dumps(obj), encoding="utf8")
                self.assertNotEqual(check().returncode, 0, key)
            shutil.copy(manifest, target)
            for name in ("timing.csv", "runs.csv", "tensors.csv", "q4k.json"):
                item = folder / name
                item.write_bytes(item.read_bytes() + b" ")
                bad = check()
                self.assertNotEqual(bad.returncode, 0)
                self.assertIn(name, bad.stderr)
                self.assertNotIn("Traceback", bad.stderr)
                shutil.copy(gguf.CASE / name, item)

    def test_reject_mislabeled_native_task_before_saving(self):
        from quantlab import llama

        self.assertTrue(hasattr(llama, "check_bench"))
        record = dict(
            build_commit="0c1f39a",
            n_threads=1,
            n_batch=2048,
            n_ubatch=512,
            gpu_info="NVIDIA RTX 5880 Ada Generation",
            type_k="f16",
            type_v="f16",
            model_n_params=2885888,
            model_size=1819648,
            backends="CUDA",
            n_gpu_layers=99,
            flash_attn=False,
            n_depth=0,
            n_prompt=128,
            n_gen=0,
            samples_ns=[1000000] * 7,
        )
        llama.check_bench(record, 1819648)
        for k, v in [
            ("n_depth", 32),
            ("type_k", "q8_0"),
            ("build_commit", "1234567"),
            ("model_size", 42),
            ("n_gpu_layers", 1),
            ("n_threads", 2),
            ("samples_ns", [0] * 7),
            ("flash_attn", True),
            ("gpu_info", "GPU-identifier"),
        ]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                llama.check_bench(dict(record, **{k: v}), 1819648)
