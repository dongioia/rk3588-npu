#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Regression tests for check_usage.py, driven as a black box.

The program is launched as a subprocess (`sys.executable -I -B check_usage.py`)
fed by a temporary JSONL file on stdin; only the exit code, stdout and stderr
are inspected. The module is never imported and its source is never read.

Positive cases pin exit 0 plus the exact accounting rows; negative cases pin
exit 1 with a line-numbered note. A build that always exits 0 therefore fails
the negative tests, and one that always exits 1 fails the positive ones.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_usage.py")
SENTINEL = "payload-sentinel-9d4c7b"
TIMEOUT_S = 20
LINE_RE = re.compile(r"\bline (\d+)\b")


def response(prompt, completion, total, cached):
    """One engine response object, as read by the program on stdin."""
    return {
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
    }


class UsageCliTests(unittest.TestCase):
    def run_cli(self, payload):
        """Write payload to a temp file, feed it on stdin, return the result."""
        self.assertTrue(os.path.isfile(SCRIPT), "check_usage.py missing at %s" % SCRIPT)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "responses.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(payload)
            with open(path, "rb") as handle:
                try:
                    return subprocess.run(
                        [sys.executable, "-I", "-B", SCRIPT],
                        stdin=handle,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=TIMEOUT_S,
                    )
                except subprocess.TimeoutExpired:
                    self.fail("check_usage.py did not exit within %d s" % TIMEOUT_S)

    def rows(self, proc):
        """Parse stdout as exactly one JSON object per request; a blank or
        non-object line violates the contract and fails."""
        rows = []
        for raw in proc.stdout.splitlines():
            try:
                rows.append(json.loads(raw))
            except ValueError:
                self.fail("stdout line is not a json object: %r" % raw)
        return rows

    def line_numbers(self, proc):
        """Physical line numbers named in the stderr note."""
        return [int(m.group(1)) for m in LINE_RE.finditer(proc.stderr)]

    # --- positive: exit 0, one row per request, progressive numbering ---

    def test_valid_batch_exit_zero_one_row_per_request(self):
        blank = "   \n"
        payload = json.dumps(response(100, 17, 117, 40)) + "\n" + blank + json.dumps(response(5, 3, 8, 0)) + "\n\n"
        proc = self.run_cli(payload)
        self.assertEqual(proc.returncode, 0, "stderr: %s" % proc.stderr)
        self.assertEqual(proc.stderr, "")
        self.assertEqual(
            self.rows(proc),
            [
                {
                    "request": 1,
                    "prompt_tokens": 100,
                    "completion_tokens": 17,
                    "cached_tokens": 40,
                    "uncached_tokens": 60,
                },
                {
                    "request": 2,
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "cached_tokens": 0,
                    "uncached_tokens": 5,
                },
            ],
        )

    def test_zero_completion_and_full_cache_exit_zero(self):
        payload = json.dumps(response(6, 0, 6, 6)) + "\n"
        proc = self.run_cli(payload)
        self.assertEqual(proc.returncode, 0, "stderr: %s" % proc.stderr)
        self.assertEqual(
            self.rows(proc),
            [
                {
                    "request": 1,
                    "prompt_tokens": 6,
                    "completion_tokens": 0,
                    "cached_tokens": 6,
                    "uncached_tokens": 0,
                }
            ],
        )

    # --- negative: exit 1 ---

    def test_no_responses_exit_one(self):
        for name, payload in (("empty input", ""), ("blank lines only", "\n   \n\t\n")):
            with self.subTest(name):
                proc = self.run_cli(payload)
                self.assertEqual(proc.returncode, 1, "stdout: %r" % proc.stdout)
                self.assertEqual(proc.stdout, "")
                self.assertIn(1, self.line_numbers(proc), "stderr: %r" % proc.stderr)

    def test_bad_json_names_physical_line_and_hides_payload(self):
        payload = (
            json.dumps(response(10, 2, 12, 0)) + "\n"
            + "\n"
            + '{"usage": {"prompt_tokens": %r, "note": "%s"}\n' % (7, SENTINEL)
        )
        proc = self.run_cli(payload)
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(proc.stdout, "")
        self.assertIn(3, self.line_numbers(proc), "stderr: %r" % proc.stderr)
        self.assertNotIn(2, self.line_numbers(proc), "stderr: %r" % proc.stderr)
        self.assertNotIn(SENTINEL, proc.stderr)
        self.assertNotIn(SENTINEL, proc.stdout)

    def test_usage_mismatches_exit_one(self):
        cases = [
            ("total mismatch", json.dumps(response(10, 5, 14, 0))),
            ("cached above prompt", json.dumps(response(10, 5, 15, 11))),
            ("negative token count", json.dumps(response(-1, 2, 1, 0))),
            ("boolean token count", json.dumps(response(1, 1, 2, 0)).replace('"prompt_tokens": 1', '"prompt_tokens": true')),
            ("missing usage", json.dumps({"choices": []})),
            ("usage not an object", json.dumps({"usage": "n/a"})),
            ("missing prompt_tokens", json.dumps({"usage": {"completion_tokens": 1}})),
            ("missing prompt_tokens_details", json.dumps({"usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})),
            ("missing cached_tokens", json.dumps({"usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5, "prompt_tokens_details": {}}})),
            ("not a json object", json.dumps([1, 2, 3])),
            ("server error response", json.dumps({"error": {"message": SENTINEL}, "usage": response(1, 1, 2, 0)["usage"]})),
        ]
        for name, payload in cases:
            with self.subTest(name):
                proc = self.run_cli(payload + "\n")
                self.assertEqual(proc.returncode, 1, "stdout: %r" % proc.stdout)
                self.assertEqual(proc.stdout, "")
                self.assertIn(1, self.line_numbers(proc), "stderr: %r" % proc.stderr)
                self.assertNotIn(SENTINEL, proc.stderr)

    def test_failure_after_a_valid_request_still_exits_one(self):
        payload = json.dumps(response(10, 2, 12, 4)) + "\n" + "{not json\n"
        proc = self.run_cli(payload)
        self.assertEqual(proc.returncode, 1)
        self.assertIn(2, self.line_numbers(proc), "stderr: %r" % proc.stderr)
        for row in self.rows(proc):
            self.assertNotEqual(row.get("request"), 2)


if __name__ == "__main__":
    unittest.main()
