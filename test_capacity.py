"""Capacity planning tests run without ROCm, model downloads or network."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from kvcalc import DTYPES, GIB, kv_cache_bytes, max_sequences, plan_capacity


def cli(*args):
    return subprocess.run(
        [sys.executable, str(Path(__file__).with_name("kvcalc.py")),
         "--layers", "80", "--kv-heads", "8", "--head-dim", "128", *args],
        capture_output=True, text=True, check=False, timeout=10,
    )


class CapacityPlanTests(unittest.TestCase):
    def test_doc_example(self):
        # 80 * 8 * 128 * 32768 * (2 tensors) * (2 bytes) = 10 GiB.
        p = plan_capacity(80, 8, 128, 32768, batch=2, concurrency=3)
        self.assertEqual(p["per_sequence_bytes"], 10 * GIB)
        self.assertEqual(p["resident_sequences"], 6)
        self.assertEqual(p["total_cache_bytes"], 60 * GIB)

    def test_legacy_batch(self):
        baseline = kv_cache_bytes(32, 8, 128, 2048, 4, "bf16")
        for b, c in ((4, 1), (1, 4), (2, 2)):
            self.assertEqual(plan_capacity(32, 8, 128, 2048, b, "bf16", c)
                             ["total_cache_bytes"], baseline)

    def test_dtype_and_context_scaling(self):
        for dtype, size in DTYPES.items():
            with self.subTest(dtype=dtype):
                self.assertEqual(plan_capacity(4, 1, 8, 10, 2, dtype, 3)
                                 ["total_cache_bytes"], 2 * 4 * 1 * 8 * 10 * 2 * 3 * size)

    def test_invalid_input(self):
        for field in ("layers", "kv_heads", "head_dim", "seq_len", "batch", "concurrency"):
            for bad in (-1, 0, 1.5, True):
                with self.subTest(field=field, bad=bad):
                    kw = dict(layers=2, kv_heads=1, head_dim=128, seq_len=100)
                    kw[field] = bad
                    with self.assertRaises(ValueError):
                        plan_capacity(**kw)
        with self.assertRaises(ValueError):
            max_sequences(1, 1, 1, 1, "fp16", -1)

    def test_budgeted_cli(self):
        r = cli("--context-length", "32768", "--batch", "2", "--concurrency", "3",
                "--dtype", "bf16", "--vram", "64", "--weights", "5", "--fit", "35", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        obj = json.loads(r.stdout)
        self.assertEqual(obj["total_cache_bytes"], 60 * GIB)
        self.assertEqual(obj["weights_and_cache_bytes"], 65 * GIB)
        self.assertTrue(obj["over_budget"])
        self.assertEqual((obj["max_sequences"], obj["max_requests"]), (3, 1))
        self.assertTrue(obj["assumptions"])

    def test_exact_fit_cli(self):
        r = cli("--seq", "32768", "--fit", "10", "--vram", "10", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        obj = json.loads(r.stdout)
        self.assertFalse(obj["over_budget"])
        self.assertEqual(obj["max_requests"], 1)

    def test_cli_invalid_budgets(self):
        for flag, val in [("--fit", "-1"), ("--vram", "0"), ("--weights", "nan"),
                          ("--vram", "inf"), ("--weights", "-1"), ("--vram", "1e-100")]:
            with self.subTest(flag=flag, val=val):
                r = cli(flag, val)
                self.assertEqual(r.returncode, 2)
                self.assertNotIn("Traceback", r.stderr)

    def test_cli_zero_free_cache(self):
        r = cli("--fit", "0", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["max_sequences"], 0)


if __name__ == "__main__":
    unittest.main()
