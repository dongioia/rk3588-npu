#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Regression tests for the two chat clients, check_json.py and check_stream.py.

Every case runs the real CLI in a subprocess against an ephemeral
ThreadingHTTPServer bound to 127.0.0.1 on port 0; the server is shut down
and closed in tearDown. JSON side: ten valid requests, one failing second
request with an immediate stop, a redirect that is refused. SSE side: an
empty stream with --expect "" still fails, and a valid stream passes only
with the exact expected text.

Standard library only. No external network, no existing endpoint.
"""

import importlib.util
import json
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECK_JSON = HERE / "check_json.py"
CHECK_STREAM = HERE / "check_stream.py"
ENDPOINT = "/v1/chat/completions"


def json_completion(text):
    return json.dumps(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": "mock",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
        }
    )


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
SSE_VALID = "data: %s\n\ndata: %s\n\ndata: [DONE]\n\n" % (CHUNK_ROLE, CHUNK_TEXT)
SSE_EMPTY = "data: [DONE]\n\n"


class ChatHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # response ends at connection close
    mode = "json-ok"
    received = []

    def do_GET(self):
        type(self).received.append({"path": self.path, "body": None})
        self._respond(200, "application/json", json_completion("ok"))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        cls = type(self)
        cls.received.append({"path": self.path, "body": body})
        if cls.mode == "json-error-second" and len(cls.received) > 1:
            self._respond(400, "application/json", '{"error": {"message": "boom"}}')
        elif cls.mode == "json-redirect":
            if self.path == "/redirect-target":
                self._respond(200, "application/json", json_completion("ok"))
            else:
                location = f"http://127.0.0.1:{self.server.server_port}/redirect-target"
                self._respond(302, "text/plain", "", extra={"Location": location})
        elif cls.mode == "json-error-body":
            self._respond(200, "application/json", '{"error": {"message": "bad"}}')
        else:
            payload = {"json-ok": json_completion("ok"),
                       "json-error-second": json_completion("ok"),
                       "sse-valid": SSE_VALID,
                       "sse-empty": SSE_EMPTY}[cls.mode]
            ctype = "application/json" if cls.mode.startswith("json") else "text/event-stream"
            self._respond(200, ctype, payload)

    def _respond(self, status, ctype, payload, extra=None):
        data = payload.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if extra:
            for name, value in extra.items():
                self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def log_message(self, format, *args):
        pass  # keep the test output clean


class ChatClientTestBase(unittest.TestCase):
    mode = "json-ok"

    def setUp(self):
        ChatHandler.mode = self.mode
        ChatHandler.received = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.assertFalse(self.thread.is_alive())

    def run_client(self, script, *extra):
        return subprocess.run(
            [sys.executable, "-I", str(script), "--base-url", self.base_url,
             "--model", "mock", "--timeout", "5", *extra],
            capture_output=True,
            text=True,
            timeout=60,
        )


class JsonTests(ChatClientTestBase):
    mode = "json-ok"

    def test_ten_valid_requests(self):
        result = self.run_client(CHECK_JSON, "--count", "10", "--expect", "ok")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("completed 10/10 requests", result.stdout)
        self.assertEqual(len(ChatHandler.received), 10)
        for record in ChatHandler.received:
            self.assertEqual(record["path"], ENDPOINT)
            body = record["body"]
            self.assertEqual(body["model"], "mock")
            self.assertFalse(body["stream"])
            self.assertEqual(len(body["messages"]), 1)
            self.assertEqual(body["messages"][0]["role"], "user")
            self.assertTrue(body["messages"][0]["content"].strip())




class ErrorSecondTests(ChatClientTestBase):
    mode = "json-error-second"

    def test_error_on_second_request_stops_immediately(self):
        result = self.run_client(CHECK_JSON, "--count", "3")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("completed 1/3 requests", result.stderr)
        self.assertNotIn("2/3", result.stderr)
        # Immediate stop: the server saw the failing second request, no third.
        self.assertEqual(len(ChatHandler.received), 2)


class RedirectRefusalTests(ChatClientTestBase):
    mode = "json-redirect"

    def test_redirect_response_is_refused(self):
        result = self.run_client(CHECK_JSON, "--count", "2")
        self.assertEqual(result.returncode, 1)
        self.assertIn("expected HTTP 200 application/json", result.stderr)
        self.assertIn("completed 0/2 requests", result.stderr)
        self.assertEqual(len(ChatHandler.received), 1)

    def test_non_loopback_base_url_is_refused_without_connecting(self):
        result = self.run_client(CHECK_JSON, "--base-url", "http://192.0.2.1:8080")
        self.assertEqual(result.returncode, 1)
        self.assertIn("loopback required", result.stderr)
        self.assertIn("completed 0/1 requests", result.stderr)
        self.assertEqual(len(ChatHandler.received), 0)


class EmptyBodyTests(ChatClientTestBase):
    mode = "json-error-body"

    def test_error_body_fails_despite_empty_expect(self):
        # An empty --expect never legitimizes an error or empty payload.
        result = self.run_client(CHECK_JSON, "--count", "1", "--expect", "")
        self.assertEqual(result.returncode, 1)
        self.assertIn("invalid response or server error", result.stderr)
        self.assertIn("completed 0/1 requests", result.stderr)


class StreamTests(ChatClientTestBase):
    mode = "sse-valid"

    def test_sse_valid_with_exact_expect(self):
        result = self.run_client(CHECK_STREAM, "--count", "1", "--expect", "ok")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("2 chunks", result.stdout)
        self.assertIn("completed 1/1 requests", result.stdout)
        self.assertEqual(len(ChatHandler.received), 1)

    def test_sse_expect_mismatch_fails(self):
        result = self.run_client(CHECK_STREAM, "--count", "1", "--expect", "nope")
        self.assertEqual(result.returncode, 1)
        self.assertIn("--expect", result.stderr)
        self.assertIn("completed 0/1 requests", result.stderr)

    def test_sse_valid_two_requests(self):
        result = self.run_client(CHECK_STREAM, "--count", "2", "--expect", "ok")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("completed 2/2 requests", result.stdout)
        self.assertEqual(len(ChatHandler.received), 2)


class EmptyStreamTests(ChatClientTestBase):
    mode = "sse-empty"

    def test_empty_sse_with_empty_expect_still_fails(self):
        result = self.run_client(CHECK_STREAM, "--count", "1", "--expect", "")
        self.assertEqual(result.returncode, 1)
        self.assertIn("carried no text", result.stderr)
        self.assertIn("completed 0/1 requests", result.stderr)
        self.assertEqual(len(ChatHandler.received), 1)


class EndpointPolicyTests(unittest.TestCase):
    def _load(self):
        spec = importlib.util.spec_from_file_location("check_json_under_test", CHECK_JSON)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_endpoint_accepts_loopback_variants(self):
        check_json = self._load()
        self.assertEqual(check_json.endpoint("http://localhost:8080"), ("127.0.0.1", 8080))
        self.assertEqual(check_json.endpoint("http://127.0.0.1"), ("127.0.0.1", None))

    def test_endpoint_rejects_non_loopback_and_extra_parts(self):
        check_json = self._load()
        for url in ("http://example.com:8080", "http://192.0.2.1:8080", "http://[C]:1",
                    "https://127.0.0.1:8080", "http://127.0.0.1:8080/path",
                    "http://user:pw@127.0.0.1:8080", "http://127.0.0.1:8080?q=1"):
            with self.subTest(url=url):
                self.assertRaises(ValueError, check_json.endpoint, url)


if __name__ == "__main__":
    unittest.main()
