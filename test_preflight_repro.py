"""Integration and provenance tests, run entirely without a GPU or online service."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import repro

ROOT = Path(__file__).resolve().parent
EXAMPLE = {"model_type":"llama","num_hidden_layers":32,"num_attention_heads":32,
           "num_key_value_heads":8,"hidden_size":4096,"max_position_embeddings":8192}


class TestPreflightCli(unittest.TestCase):
    def run_it(self, model=EXAMPLE, target="gfx942", budget="3", extra=()):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(json.dumps(model))
            return subprocess.run([sys.executable, str(ROOT / "preflight.py"), "--config", str(p),
                                   "--target", target, "--kv-budget-gib", budget,
                                   "--concurrency", "4", "--context", "4096", *extra],
                                  capture_output=True, text=True, timeout=10)

    def test_plan_does_not_launch(self):
        p = self.run_it()
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        self.assertEqual(plan["kv"]["total_cache_bytes"], 2 * 1024**3)
        self.assertEqual(plan["candidate_scheduler_args"], ["--max-model-len","4096","--max-num-seqs","4"])

    def test_insufficient_net_budget(self):
        p = self.run_it(budget="0.75")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(json.loads(p.stdout)["modeled_resident_limit"], 1)

    def test_unverified_fp8_and_partial_batches(self):
        p = self.run_it(target="gfx90a", extra=["--kv-dtype","fp8"])
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(json.loads(p.stdout)["candidate_scheduler_args"], [])
        p = self.run_it(budget="1.75", extra=["--batch","2"])
        self.assertEqual(json.loads(p.stdout)["candidate_scheduler_args"][-1], "2")

    def test_unknown_silicon(self):
        p = self.run_it(target="gfx9999")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(json.loads(p.stdout)["candidate_scheduler_args"], [])

    def test_reject_unsupported_layouts_or_budgets(self):
        for model, budget in [(dict(EXAMPLE, sliding_window=1024), "3"),
                              (dict(EXAMPLE, model_type="deepseek_v2"), "3"), (dict(EXAMPLE, model_type=[]), "3"),
                              (dict(EXAMPLE, num_key_value_heads=7), "3"),
                              (dict(EXAMPLE, max_position_embeddings=512), "3"),
                              (EXAMPLE, "nan"), (EXAMPLE, "-1")]:
            with self.subTest(model=model,budget=budget):
                self.assertEqual(self.run_it(model=model,budget=budget).returncode, 2)


class TestManifest(unittest.TestCase):
    def args(self, **kw):
        values = dict(model="test", requests=8, concurrency=2, max_tokens=30, warmup=1,
                      timeout=4, no_usage=False, prompt="private prompt", api_key="secret",
                      base_url="https://secret@sample", environment=None, server_local=False)
        values.update(kw)
        return argparse.Namespace(**values)

    def test_remote_unknowns_and_no_credentials(self):
        with mock.patch("repro.probe_local", side_effect=AssertionError("unexpected probe")):
            m = repro.collect_manifest(self.args())
        self.assertTrue(all(v is None for v in m["server"].values()))
        self.assertNotIn("secret", json.dumps(m))
        self.assertNotIn("private prompt", json.dumps(m))
        self.assertEqual(len(m["workload"]["prompt_sha256"]), 64)

    def test_server_local_and_operator(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"env.json"
            p.write_text(json.dumps({"rocm":"operator-version","model_config":{"revision":"r2"},
                                     "serving":{"tensor_parallel_size":2}}))
            with mock.patch("repro.probe_local", return_value={"rocm":"local","torch":"2.6","vllm":None}):
                m = repro.collect_manifest(self.args(environment=str(p),server_local=True))
        self.assertEqual(m["server"]["rocm"], "operator-version")
        self.assertEqual(m["server_field_sources"]["torch"], "server_local")
        self.assertEqual(m["server_field_sources"]["vllm"], "unknown")
        self.assertEqual(m["server"]["serving"]["tensor_parallel_size"], 2)

    def test_allowlist_and_size(self):
        for raw in ['{"api_key":"x"}', '{"serving":{"token":"x"}}',
                    '{"serving":{"gpu_memory_utilization":NaN}}', " "*65537, "not JSON"]:
            with self.subTest(raw=raw[:30]), tempfile.TemporaryDirectory() as d:
                p = Path(d)/"env.json"
                p.write_text(raw)
                with self.assertRaises(ValueError):
                    repro.load_operator(p)

if __name__ == "__main__":
    unittest.main()
