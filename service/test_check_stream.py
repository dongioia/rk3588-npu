#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Local tests for check_stream.py against an ephemeral loopback server.

Both cases run the real CLI in a subprocess against a ThreadingHTTPServer
bound to 127.0.0.1 on an ephemeral port:

  * two complete SSE streams: exit 0, both requests reported, and the
    request JSON the server received is checked (path, stream, model, prompt);
  * one truncated stream (chunks sent, connection closed without [DONE]):
    non-zero exit.

Standard library only. No external network, no existing endpoint.
"""

import json
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CHECK_STREAM = Path(__file__).resolve().parent / "check_stream.py"
ENDPOINT = "/v1/chat/completions"

CHUNK_ROLE = json.dumps(
    {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "mock",
        "choices": [
            {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
        ],
    }
)
CHUNK_TEXT = json.dumps(
    {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "mock",
        "choices": [
            {"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}
        ],
    }
)
COMPLETE_SSE = (
    "data: %s\n\n" % CHUNK_ROLE
    + "data: %s\n\n" % CHUNK_TEXT
    + "data: [DONE]\n\n"
)
# Two chunks and then the connection closes: no [DONE] marker.
TRUNCATED_SSE = "data: %s\n\ndata: %s\n\n" % (CHUNK_ROLE, CHUNK_TEXT)


class StreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # response ends at connection close
    mode = "complete"
    received = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).received.append(
            {
                "path": self.path,
                "content_type": self.headers.get("Content-Type"),
                "body": body,
            }
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        payload = COMPLETE_SSE if type(self).mode == "complete" else TRUNCATED_SSE
        self.wfile.write(payload.encode("utf-8"))
        self.wfile.flush()

    def log_message(self, format, *args):
        pass  # keep the test output clean


def serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


class CheckStreamTestBase(unittest.TestCase):
    mode = "complete"

    def setUp(self):
        StreamHandler.mode = self.mode
        StreamHandler.received = []
        self.server, self.thread = serve(StreamHandler)
        self.base_url = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def run_client(self, *extra):
        return subprocess.run(
            [
                sys.executable,
                "-I",
                str(CHECK_STREAM),
                "--base-url",
                self.base_url,
                "--model",
                "mock",
                *extra,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )


class CompleteStreamTests(CheckStreamTestBase):
    mode = "complete"

    def test_two_complete_requests_are_reported(self):
        result = self.run_client("--count", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("completed 2/2 requests", result.stdout)
        # The server saw exactly two POSTs with the expected JSON.
        self.assertEqual(len(StreamHandler.received), 2)
        for record in StreamHandler.received:
            self.assertEqual(record["path"], ENDPOINT)
            self.assertEqual(record["content_type"], "application/json")
            body = record["body"]
            self.assertEqual(body["model"], "mock")
            self.assertTrue(body["stream"])
            self.assertEqual(len(body["messages"]), 1)
            self.assertEqual(body["messages"][0]["role"], "user")
            self.assertTrue(body["messages"][0]["content"].strip())


class TruncatedStreamTests(CheckStreamTestBase):
    mode = "truncated"

    def test_truncated_stream_exits_non_zero(self):
        result = self.run_client("--count", "1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("[DONE]", result.stderr)
        self.assertIn("completed 0/1 requests", result.stderr)
        self.assertEqual(len(StreamHandler.received), 1)


if __name__ == "__main__":
    unittest.main()