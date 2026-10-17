import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import threading
import unittest
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


ROOT = Path(__file__).resolve().parents[2]


class BenchmarkSeriesTests(unittest.TestCase):
    def setUp(self):
        self.work = ROOT / ".benchmark-runs" / ("series-test-" + uuid.uuid4().hex)
        self.work.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.work)
        (self.work / "scripts/lib").mkdir(parents=True)
        for name in ("benchmark-series.sh", "benchmark-model.sh",
                     "benchmark-config.sh", "benchmark-api.py", "lib/common.sh"):
            shutil.copy2(ROOT / "scripts" / name, self.work / "scripts" / name)
        self.requests = []
        self.prompt_tokens = 23
        self.http_error = False
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append(body)
                if owner.http_error:
                    self.send_error(503, "test server failure")
                    return
                data = json.dumps({
                    "choices": [{"finish_reason": "length"}],
                    "usage": {
                        "prompt_tokens": owner.prompt_tokens,
                        "completion_tokens": body["max_tokens"],
                    },
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        hardware = self.work / "hardware/4x-rtx8000"
        hardware.mkdir(parents=True)
        (hardware / "profile.env").write_text("")
        self.target = self.work / "targets/test"
        (self.target / "profiles").mkdir(parents=True)
        (self.target / "target.env").write_text(
            "DEFAULT_PROFILE=default\nBACKEND=llama.cpp\nMODEL_ALIAS=test-model\n"
            f"SERVER_HOST=127.0.0.1\nSERVER_PORT={self.server.server_port}\n"
        )
        profile = (
            "CTX_SIZE=128\nBATCH_SIZE=16\nUBATCH_SIZE=8\nCACHE_PROMPT=0\n"
        )
        (self.target / "profiles/default.env").write_text(profile)
        (self.target / "profiles/explicit.env").write_text(profile)
        self.prompt = "Exact UTF-8 fixture: café\r\nPreserve CRLF.\r\n"
        (self.target / "prompt.txt").write_bytes(self.prompt.encode())
        self.baseline = (
            "BENCHMARK_CONTEXT_SIZE=128\nBENCHMARK_BATCH_SIZE=16\n"
            "BENCHMARK_UBATCH_SIZE=8\nBENCHMARK_PREFILL_TOKENS_SHORT=8\n"
            "BENCHMARK_PREFILL_TOKENS_LONG=16\nBENCHMARK_OUTPUT_TOKENS=4\n"
            "BENCHMARK_REPETITIONS=1\n"
            "BENCHMARK_API_PROMPT_FILE=targets/test/prompt.txt\n"
            f"BENCHMARK_API_PROMPT_SHA256={hashlib.sha256(self.prompt.encode()).hexdigest()}\n"
            "BENCHMARK_API_PROMPT_TOKENS=23\nBENCHMARK_API_OUTPUT_TOKENS=4\n"
            "BENCHMARK_API_PREFILL_OUTPUT_TOKENS=1\n"
            "BENCHMARK_API_CONCURRENCY=2\nBENCHMARK_API_REQUESTS=3\n"
            "BENCHMARK_TEMPERATURE=0\nBENCHMARK_CACHE_STATE=cold\n"
        )
        (self.target / "benchmark.env").write_text(self.baseline)
        self.output = self.work / "output with spaces"

    def run_series(self, *args, baseline=None):
        import os
        env = os.environ.copy()
        env.pop("BASELINE", None)
        env["HARDWARE_PROFILE"] = "4x-rtx8000"
        if baseline:
            env["BASELINE"] = str(baseline)
        return subprocess.run(
            ["bash", str(self.work / "scripts/benchmark-series.sh"),
             "test", *args, "--output-dir", str(self.output)],
            cwd=self.work, env=env, capture_output=True, text=True, timeout=20,
        )

    def test_order_shapes_exact_prompt_and_provenance(self):
        result = self.run_series()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([r["max_tokens"] for r in self.requests], [4, 1, 4, 4, 4])
        for request in self.requests:
            self.assertEqual(request["messages"][0]["content"], self.prompt)
            self.assertEqual(request["model"], "test-model")
            self.assertEqual(request["temperature"], 0)
        self.assertEqual((self.output / "prompt.txt").read_bytes(), self.prompt.encode())
        self.assertEqual((self.output / "benchmark.env").read_text(), self.baseline)
        manifest = (self.output / "comparison-manifest.env").read_text()
        self.assertIn("PROFILE=default\n", manifest)
        self.assertIn("BENCHMARK_API_PROMPT_TOKENS=23\n", manifest)
        for stage, output in (("api-decode", 4), ("api-prefill", 1)):
            data = json.loads((self.output / f"{stage}.json").read_text())
            self.assertEqual(data["completion_tokens"], output)
        data = json.loads((self.output / "api-throughput.json").read_text())
        self.assertEqual((data["concurrency"], data["total_requests"]), (2, 3))
        commands = (self.output / "commands.log").read_text().splitlines()
        self.assertEqual(len(commands), 3)
        self.assertIn("--concurrency 1 --requests 1", commands[0])
        self.assertIn("--concurrency 1 --requests 1", commands[1])
        self.assertIn("--concurrency 2 --requests 3", commands[2])
        self.assertEqual((self.output / "series-status.txt").read_text(), "complete\n")

    def test_explicit_profile_and_baseline_override(self):
        alternate = self.target / "alternate.env"
        alternate.write_text(self.baseline.replace(
            "BENCHMARK_API_OUTPUT_TOKENS=4", "BENCHMARK_API_OUTPUT_TOKENS=7"
        ).replace("BENCHMARK_API_REQUESTS=3", "BENCHMARK_API_REQUESTS=2"))
        result = self.run_series("explicit", baseline=alternate)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([r["max_tokens"] for r in self.requests], [7, 1, 7, 7])
        manifest = (self.output / "comparison-manifest.env").read_text()
        self.assertIn("PROFILE=explicit\n", manifest)
        self.assertIn(f"BENCHMARK_BASELINE={alternate}\n", manifest)

    def test_refuses_existing_directory_without_overwriting(self):
        self.output.mkdir()
        sentinel = self.output / "api-decode.json"
        sentinel.write_text("existing evidence")
        result = self.run_series()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("output directory must be new", result.stderr)
        self.assertEqual(sentinel.read_text(), "existing evidence")
        self.assertEqual(self.requests, [])

    def test_http_failure_stops_series_and_preserves_error(self):
        self.http_error = True
        result = self.run_series()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("503", result.stderr)
        self.assertEqual(len(self.requests), 1)
        self.assertFalse((self.output / "api-prefill.json").exists())
        self.assertIn("503", (self.output / "api-decode.stderr.log").read_text())
        self.assertIn("failed: api-decode", (self.output / "series-status.txt").read_text())
        self.assertTrue((self.output / "comparison-manifest.env").is_file())

    def test_prompt_token_mismatch_stops_series(self):
        self.prompt_tokens = 22
        result = self.run_series()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expected 23, got 22", result.stderr)
        self.assertEqual(len(self.requests), 1)
        self.assertFalse((self.output / "api-throughput.json").exists())

    def test_prompt_checksum_and_profile_validation_precede_requests(self):
        (self.target / "prompt.txt").write_text("changed fixture")
        result = self.run_series()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("benchmark prompt checksum mismatch", result.stderr)
        self.assertEqual(self.requests, [])
        shutil.rmtree(self.output)
        (self.target / "prompt.txt").write_bytes(self.prompt.encode())
        (self.target / "profiles/default.env").write_text(
            "CTX_SIZE=129\nBATCH_SIZE=16\nUBATCH_SIZE=8\nCACHE_PROMPT=0\n"
        )
        result = self.run_series()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CTX_SIZE=129 does not match baseline value 128", result.stderr)
        self.assertEqual(self.requests, [])


if __name__ == "__main__":
    unittest.main()
