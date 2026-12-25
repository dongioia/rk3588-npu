#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Tests for quality.py: client, resume, summary and the graders.

A fake server on 127.0.0.1 stands in for the model. No network is needed. The shell cases
of the self test run only where docker and the sandbox image are present.
"""

import contextlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import common
import exam1
import exam2
import quality


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data):
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.reply(200, {"data": [{"id": "fake"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.bodies.append(body)
        status = self.server.statuses.pop(0) if self.server.statuses else 200
        if status != 200:
            return self.reply(status, {"error": "no"})
        message = {"role": "assistant", "content": "Potenza"}
        if body.get("tools") and body["messages"][-1]["role"] == "user":
            message = {"content": "", "tool_calls": [{"id": "c1", "type": "function",
                       "function": {"name": "get_weather", "arguments": '{"city": "Bari"}'}}]}
        self.reply(200, {"choices": [{"message": message, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 5, "completion_tokens": 3}})


class Client(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        self.server.bodies, self.server.statuses = [], []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.dir = tempfile.TemporaryDirectory()
        self.out = Path(self.dir.name) / "answers.json"
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.dir.cleanup()

    def test_request_fields_and_tool_turn(self):
        answers = quality.run(self.url, self.out, only=["report.it"])
        first, second = self.server.bodies
        self.assertEqual(
            {k: v for k, v in first.items() if k not in ("messages", "tools")},
            dict(model="fake", temperature=0, seed=1, max_tokens=900, cache_prompt=False,
                 enable_thinking=False, rocket_batch_tail="auto"))
        self.assertEqual([m["role"] for m in second["messages"]], ["user", "assistant", "tool"])
        self.assertEqual(second["messages"][2]["tool_call_id"], "c1")
        self.assertEqual(len(answers["report.it"]), 2)

    def test_extra_adds_and_removes_fields(self):
        quality.run(self.url, self.out, only=["capital.it"], extra={"rocket_batch_tail": None, "x": 1})
        self.assertNotIn("rocket_batch_tail", self.server.bodies[0])
        self.assertEqual(self.server.bodies[0]["x"], 1)

    def test_resume_asks_only_what_is_missing(self):
        self.server.statuses = [200, 503]
        with self.assertRaises(quality.urllib.error.HTTPError):
            quality.run(self.url, self.out, only=["capital"])
        self.assertEqual(list(json.loads(self.out.read_text())), ["capital.it"])
        answers = quality.run(self.url, self.out, only=["capital"])
        self.assertEqual(list(answers), ["capital.it", "capital.en"])
        self.assertEqual(len(self.server.bodies), 3)

    def test_rejected_request_is_saved_and_not_retried(self):
        self.server.statuses = [400]
        quality.run(self.url, self.out, only=["capital.it"])
        answers = quality.run(self.url, self.out, only=["capital.it"])
        self.assertEqual(answers["capital.it"][0]["finish"], "error")
        self.assertEqual(len(self.server.bodies), 1)

    def test_unknown_id(self):
        with self.assertRaises(SystemExit):
            quality.run(self.url, self.out, only=["capital", "nothing"])

    def test_grade_and_summary(self):
        quality.run(self.url, self.out, only=["capital", "hotel.it", "who.it"])
        with mock.patch.object(common, "check_sandbox"):
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                verdicts = quality.grade([self.out])
        self.assertEqual({k: v["pass"] for k, v in verdicts["answers"].items()},
                         {"capital.it": True, "capital.en": True, "hotel.it": False, "who.it": False})
        self.assertIn("== answers: 2/4  IT 1/24  EN 1/24  shell 0/0  tools 0/0  text 0/1  answer 2/3"
                      "  tokens 12", printed.getvalue())
        self.assertEqual(json.loads((self.out.parent / "grades.json").read_text()), verdicts)


class Graders(unittest.TestCase):
    def test_ids_are_unique_across_exams(self):
        ids = [job[0] for module in (exam1, exam2) for job in module.jobs()]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 48 + 8 + 120)

    def test_exam2_has_two_samples_of_each_kind(self):
        self.assertFalse([t[0] for t in exam2.TASKS if len(t[6]) < 2 or len(t[7]) < 2])

    def test_selftest_without_shell(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(quality.selftest(shell=False), 0)

    def test_full_selftest(self):
        try:
            common.check_sandbox()
        except common.SandboxError as e:
            self.skipTest(str(e))
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(quality.selftest(), 0)
        self.assertIn("selftest OK 48 cases", printed.getvalue())
        self.assertIn("selftest OK 410 cases", printed.getvalue())

    def test_missing_docker_is_an_error_not_a_verdict(self):
        with mock.patch.object(common.shutil, "which", return_value=None):
            with self.assertRaisesRegex(common.SandboxError, "docker is required"):
                common.check_sandbox()


if __name__ == "__main__":
    unittest.main()
