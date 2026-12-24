"""Regression tests for gfxmap's static, versioned vLLM advice (no GPU)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

import gfxmap


class HardwareAdviceTests(unittest.TestCase):
    def cli(self, *args):
        return subprocess.run([sys.executable, str(Path(gfxmap.__file__)), *args],
                              capture_output=True, text=True, check=False)

    def test_cdna3_qualified_id(self):
        r = gfxmap.advice(" GFX942:sramecc+:xnack- ")
        self.assertEqual(r["target"], "gfx942")
        self.assertEqual(r["status"], "conditional")
        self.assertIn("ROCM_AITER_FA", r["attention"])
        self.assertIn("E4M3FNUZ", " ".join(r["notes"]))
        self.assertNotIn("--quantization", r["serve_args"])
        self.assertEqual(r["build_env"], {"PYTORCH_ROCM_ARCH": "gfx942"})
        self.assertEqual(r["reference_rocm_min"], "6.3")

    def test_fp8_and_aiter_are_separate(self):
        for arch in ("gfx1200", "gfx1201"):
            r = gfxmap.advice(arch)
            self.assertIn("E4M3FN ", " ".join(r["notes"]))
            self.assertFalse(any("AITER" in b for b in r["attention"]))
            self.assertTrue(r["quantization"])

    def test_mi200_and_rdna3_no_fp8_recommendation(self):
        for arch in ("gfx90a", "gfx1100", "gfx1151"):
            r = gfxmap.advice(arch)
            self.assertEqual(r["quantization"], [])
            self.assertEqual(r["target_support"], "supported")
            self.assertEqual(r["status"], "conditional")

    def test_early_stepping_and_unlisted_do_not_inherit_profile(self):
        for arch in ("gfx940", "gfx941", "gfx1103", "gfx908", "gfx9999"):
            r = gfxmap.advice(arch)
            self.assertEqual(r["status"], "unknown")
            self.assertIsNone(r["reference_rocm_min"])
            self.assertEqual(r["build_env"], {})
            self.assertEqual(r["attention"], [])
            self.assertEqual(r["serve_args"], [])

    def test_cli_handles_mixed_input_as_valid_json_with_failure_status(self):
        p = self.cli("gfx950", "gfx000", "--json")
        self.assertEqual(p.returncode, 1)
        a, b = json.loads(p.stdout)
        self.assertEqual(a["reference_rocm_min"], "7.0")
        self.assertEqual(gfxmap.advice("gfx1150")["reference_rocm_min"], "7.0.2")
        self.assertIn("MX formats", " ".join(a["notes"]))
        self.assertFalse(b["known"])
        self.assertIn("v0.19.0", a["sources"]["selector"])

    def test_all_prints_every_target_once(self):
        p = self.cli("--all", "--json")
        self.assertEqual(p.returncode, 0)
        self.assertEqual([r["target"] for r in json.loads(p.stdout)], sorted(gfxmap.ARCH))

    def test_advice_text_and_missing_target(self):
        p = self.cli("--advice", "gfx942")
        self.assertEqual(p.returncode, 0)
        self.assertIn("attention candidates:", p.stdout)
        self.assertIn("not probed", p.stdout)
        self.assertEqual(self.cli("--advice").returncode, 2)

    def test_default_cli_remains_descriptive(self):
        p = self.cli("gfx942")
        self.assertEqual(p.returncode, 0)
        self.assertIn("CDNA 3", p.stdout)
        self.assertNotIn("attention candidates:", p.stdout)
