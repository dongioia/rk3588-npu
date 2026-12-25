#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Tests for speed.py against a fake streaming server on 127.0.0.1."""

import contextlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import speed


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        raw = b'{"data":[{"id":"fake"}]}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.bodies.append(body)
        if "prompt" in body and self.server.no_completions:
            self.send_response(400)
            self.end_headers()
            return
        chat = "messages" in body
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        events = [{"choices": [{"delta": {"content": t}} if chat else {"text": t}]} for t in "ab"]
        events.append({"choices": [{"finish_reason": "length", **({"delta": {}} if chat else {"text": ""})}]})
        events.append({"choices": [], "usage": {"completion_tokens": 3}})
        for event in events:
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


class Speed(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        self.server.bodies, self.server.no_completions = [], False
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.dir = tempfile.TemporaryDirectory()
        self.out = Path(self.dir.name) / "speed.json"
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.dir.cleanup()

    def test_all_requests(self):
        result = speed.measure(self.url, self.out, prompt=[1, 2, 3])
        self.assertEqual(len(result["records"]), 3 + 6)
        first, chat = self.server.bodies[0], self.server.bodies[3]
        self.assertEqual((first["max_tokens"], first["seed"], first["prompt"]), (129, 42, [1, 2, 3]))
        self.assertEqual((chat["max_tokens"], chat["seed"], chat["rocket_batch_tail"]), (128, 42, "auto"))
        record = result["records"][0]
        self.assertEqual((record["text"], record["tokens"], record["finish"]), ("ab", 3, "length"))
        self.assertGreaterEqual(record["total_s"], record["last_text_s"])
        self.assertAlmostEqual(record["decode_ms_per_token"],
                               (record["last_text_s"] - record["first_text_s"]) * 1000 / 2)
        self.assertEqual(json.loads(self.out.read_text()), result)

    def test_token_prompt_not_accepted(self):
        self.server.no_completions = True
        result = speed.measure(self.url, self.out, prompt=[1])
        self.assertEqual((len(result["records"]), len(result["skipped"])), (6, 3))

    def test_wrong_prompt_and_existing_output(self):
        path = Path(self.dir.name) / "p.json"
        path.write_text("[[1]]")
        with self.assertRaises(SystemExit):
            speed.fixed_prompt(path)
        self.out.write_text("{}")
        with self.assertRaises(SystemExit):
            speed.measure(self.url, self.out)


if __name__ == "__main__":
    unittest.main()
