"""Profiler tests. All GPU telemetry is synthetic; no model/GPU is contacted."""

import argparse
import contextlib
import http.server
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error

from bench_profile import Sampler, report
from vramwatch import read_vram


class CorrelationTests(unittest.TestCase):
    @staticmethod
    def row(t, used):
        return {"t_s": t, "read_s": 0,
                "cards": {"a": {"used_bytes": used, "total_bytes": 100},
                          "b": {"used_bytes": 100-used, "total_bytes": 100}}}

    @staticmethod
    def stream(start, *deltas):
        return {"ok": True, "stream_timeline": {"start_s": start, "content_delta_s": list(deltas)}}

    def test_matches_events_by_device_and_time(self):
        rows = [self.row(i, i*10) for i in [1, 2, 3]]
        records = [self.stream(i-i*.01, i, i+i*.02) for i in [1, 2, 3]]
        records.append(self.stream(20, 21, 23))  # stale telemetry is not used
        records.append({"ok": False})
        p = report(rows, records, .2)
        for card, sign in [("a", 1), ("b", -1)]:
            for metric in ("ttft_ms", "inter_chunk_ms"):
                m = p["correlations"][card][metric]
                self.assertAlmostEqual(m["pearson_r"], sign)
                self.assertEqual((m["paired_samples"], m["matched_events"], m["total_events"]), (3, 3, 4))

    def test_sample_weighting_and_insufficient_data(self):
        p = report([self.row(1, 10)], [self.stream(.7, 1, 1.01, 1.02, 1.03)], .1)
        m = p["correlations"]["a"]["inter_chunk_ms"]
        self.assertEqual((m["paired_samples"], m["matched_events"]), (1, 3))
        self.assertIsNone(m["pearson_r"])
        rows = [self.row(i, 5) for i in [1, 2, 3]]
        p = report(rows, [self.stream(i-.4, i) for i in [1, 2, 3]], .1, "read failed")
        self.assertEqual(p["status"], "partial")
        self.assertEqual(p["correlations"]["a"]["ttft_ms"]["reason"], "constant series")

    def test_bad_sensor_rows_do_not_create_measurements(self):
        for rows in [[], [("a", float("nan"), 3)], [("a", -2, 4)], [("a", 7, 4)]]:
            s = Sampler(.1, reader=lambda: rows)
            s.start()
            s.stop()
            self.assertTrue(s.error)
            self.assertFalse(s.samples)

    def test_long_sensor_read_not_used_for_tight_match(self):
        row = self.row(1, 10)
        row["read_s"] = 1.0
        p = report([row], [self.stream(.9, 1)], .1)
        self.assertEqual(p["correlations"]["a"]["ttft_ms"]["matched_events"], 0)

    def test_multicard_text_layout(self):
        text = ("GPU[0] : VRAM Total Memory (B): 100\nGPU[1] : VRAM Total Memory (B): 200\n"
                "GPU[1] : VRAM Total Used Memory (B): 45\nGPU[0] : VRAM Total Used Memory (B): 33\n")
        with patch("vramwatch.shutil.which", return_value="/mock/rocm-smi"), patch(
                "vramwatch.subprocess.run", side_effect=[
                    subprocess.CompletedProcess([], 1, ""), subprocess.CompletedProcess([], 0, text)]):
            self.assertEqual(read_vram(), [("card0", 33, 100), ("card1", 45, 200)])


class ProfileCLITests(unittest.TestCase):
    def test_real_cli_with_fixture_sensor_and_missing_sensor(self):
        class SSE(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert body.get("return_token_ids") is True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ids in [[11], [12], [13, 14], None, [16], [17]]:
                    time.sleep(.055)
                    choice = {"delta": {"content": "fake text"}}
                    if ids is not None:
                        choice["token_ids"] = ids
                    event = {"choices": [choice]}
                    self.wfile.write(("data: "+json.dumps(event)+"\n\n").encode())
                    self.wfile.flush()
                self.wfile.write(b'data: {"usage":{"completion_tokens":9}}\n\ndata: [DONE]\n\n')
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SSE)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bench = str(Path(__file__).resolve().with_name("bench.py"))
            url = "http://127.0.0.1:%d" % server.server_port
            cmd = [sys.executable, bench, "--base-url", url, "--model", "fixture", "--requests", "2",
                   "--concurrency", "1", "--warmup", "0", "--profile-vram", "--token-timing", "--vram-interval", ".05",
                   "--json", str(tmp/"result.json")]
            env = dict(os.environ, PATH=str(tmp), NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
            for available in [False, True]:
                if available:
                    fake = tmp / "rocm-smi"
                    fake.write_text("#!"+sys.executable+"\nprint("+
                                    repr('{"card0":{"VRAM Total Used Memory (B)":42,"VRAM Total Memory (B)":120}}')+")\n")
                    fake.chmod(0o755)
                result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                data = json.loads((tmp/"result.json").read_text(),
                                  parse_constant=lambda v: self.fail("invalid JSON: "+v))
                p = data["vram_profile"]
                self.assertEqual(p["status"], "ok" if available else "unavailable")
                self.assertEqual(len(data["results"]), 2)
                for result in data["results"]:
                    self.assertEqual(result["counted"], "usage")
                    self.assertEqual(result["tokens"], 9)
                    self.assertEqual(len(result["stream_timeline"]["content_delta_s"]), 6)
                    self.assertEqual(result["verified_token_gaps"], 2)
                    self.assertGreater(result["mean_verified_itl_ms"], 0)
                self.assertEqual(data["summary"]["verified_token_gaps"], 4)
                self.assertNotIn("fake text", json.dumps(data))
                if available:
                    self.assertGreaterEqual(len(p["samples"]), 3)
                    self.assertGreater(p["correlations"]["card0"]["inter_chunk_ms"]["matched_events"], 0)
                    self.assertEqual(p["correlations"]["card0"]["verified_inter_token_ms"]["total_events"], 4)
                    self.assertIsNone(p["correlations"]["card0"]["inter_chunk_ms"]["pearson_r"])

    def test_retries_without_extensions_and_never_logs_echoed_secrets(self):
        import bench
        secret = "mock-private-string"
        args = argparse.Namespace(base_url="http://localhost", model="m", prompt="p", max_tokens=4,
                                  api_key=secret, timeout=1, no_usage=False, token_timing=True)
        def httperror(status):
            return urllib.error.HTTPError("http://host/" + secret, status, secret, {}, None)
        for fallback in [httperror(401), urllib.error.URLError(secret), {"ok": True}]:
            responses = [httperror(400), fallback]
            results = []
            with patch("bench.one_request", side_effect=responses) as call:
                bench.run_once(args, 0, threading.Lock(), results)
            self.assertNotIn(secret, json.dumps(results))
            self.assertEqual(call.call_count, 2)
            self.assertFalse(call.call_args.kwargs.get("token_timing", False))
            self.assertFalse(call.call_args.kwargs["want_usage"])
            if results[0]["ok"]:
                self.assertIsNone(results[0]["mean_verified_itl_ms"])
                self.assertEqual(results[0]["verified_token_gaps"], 0)
        stderr = io.StringIO()
        with patch("bench.one_request", side_effect=httperror(401)), contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(bench.main(["--base-url", "http://localhost", "--model", "m",
                                         "--requests", "1", "--warmup", "1"]), 1)
        self.assertNotIn(secret, stderr.getvalue())
        self.assertIn("HTTP 401", stderr.getvalue())

    def test_invalid_url_is_argparse_error_not_traceback(self):
        import bench
        for bad in ["http://[127.0.0.1", "http://name:secret@host", "http://host?q=secret"]:
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                bench.main(["--base-url", bad, "--model", "m"])
            self.assertEqual(raised.exception.code, 2)
            self.assertNotIn("secret", stderr.getvalue())

    def test_remote_requires_explicit_same_host_assertion(self):
        import bench
        with self.assertRaises(SystemExit) as raised:
            bench.main(["--base-url", "https://remote.invalid", "--profile-vram", "--model", "x"])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
