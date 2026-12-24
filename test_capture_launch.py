import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from capture_launch import capture

ROOT = Path(__file__).resolve().parent


class TestLaunchCapture(unittest.TestCase):
    @mock.patch("capture_launch.probe_local",return_value={"rocm":"test", "torch":None})
    def test_allowlist_and_overrides(self, probe):
        m = capture("example/model", ["--dtype","auto","--max-model-len=256",
                    "--api-key","do-not-archive","--max-model-len","512",
                    "--enable-prefix-caching","--no-enable-prefix-caching",
                    "--revision","abc"], ROOT/"examples/dense-model.json")
        self.assertEqual(m["serving"], {"max_model_len":512, "enable_prefix_caching":False})
        self.assertEqual(m["model_config"]["dtype"], "auto")
        self.assertEqual(m["model_config"]["revision"], "abc")
        self.assertEqual(m["model_config"]["num_attention_heads"], 32)
        self.assertNotIn("do-not-archive", json.dumps(m))

    @unittest.skipIf(os.name == "nt", "bash launcher test")
    def test_launcher_hook_with_no_actual_vllm(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            out = folder/"env.json"
            stub = folder/"vllm"
            stub.write_text("#!/bin/sh\nprintf 'fixture vllm invoked\\n'\n")
            stub.chmod(0o700)
            args = ["bash", str(ROOT/"serve_vllm.sh"), "example/test", "1024", "1"]
            env = dict(os.environ, PATH=td+os.pathsep+os.environ["PATH"],
                       BENCH_ENV_OUT=str(out), MODEL_CONFIG_PATH=str(ROOT/"examples/dense-model.json"),
                       EXTRA_ARGS="--api-key fixture-private --max-num-seqs 2")
            p = subprocess.run(args, env=env, text=True, capture_output=True, timeout=45)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("fixture vllm invoked", p.stdout)
            self.assertNotIn("fixture-private", p.stdout+p.stderr+out.read_text())
            m = json.loads(out.read_text())
            self.assertEqual(m["serving"]["max_model_len"], 1024)
            self.assertEqual(m["serving"]["max_num_seqs"], 2)
