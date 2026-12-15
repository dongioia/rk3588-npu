# SPDX-License-Identifier: MIT
"""Regression tests for the summarize_usage.py CLI contract.

The module is never imported and its source is never inspected: every case
spawns the CLI as a subprocess (sys.executable -I -B) with a temporary
JSONL file on stdin and a timeout. A valid ten-line batch must exit 0 and
print exactly one JSON summary of the four token sums; any malformed,
invalid, inconsistent, out-of-order or wrong-sized batch must exit 1, print
nothing on stdout and a diagnostic on stderr. Together the success and
failure pairs also kill a build that always exits 0 or always exits 1.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

TARGET = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "summarize_usage.py")
TIMEOUT_S = 15
SENTINEL = 987654


class SummarizeUsageCliTest(unittest.TestCase):

    def run_cli(self, lines):
        """Write `lines` as JSONL into a temp file, run the CLI on that file."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "batch.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                for line in lines:
                    handle.write(line + "\n")
            with open(path, "rb") as handle:
                proc = subprocess.run(
                    [sys.executable, "-I", "-B", TARGET],
                    stdin=handle,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=TIMEOUT_S,
                )
        return proc

    def record(self, request, prompt=None, completion=None, cached=None,
               uncached=None):
        """One per-request line; when unpinned the split sums to prompt."""
        if prompt is None:
            prompt = SENTINEL + request
        if completion is None:
            completion = 3 * request
        if cached is None:
            cached = 7 * request
        if uncached is None:
            uncached = prompt - cached
        return json.dumps({
            "request": request,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cached_tokens": cached,
            "uncached_tokens": uncached,
        })

    def batch(self, count=10, zeros=False):
        lines = []
        for request in range(1, count + 1):
            if zeros:
                lines.append(self.record(request, 0, 0, 0, 0))
            else:
                lines.append(self.record(request))
        return lines

    def replace(self, index, line):
        """Valid batch with position `index` replaced by `line`."""
        lines = self.batch()
        lines[index] = line
        return lines

    def expect_success(self, proc, expected, why):
        self.assertEqual(0, proc.returncode,
                         "%s: expected exit 0, got %d stderr=%r"
                         % (why, proc.returncode, proc.stderr))
        self.assertEqual("", proc.stderr.decode("utf-8").strip(),
                         "%s: no note expected on stderr" % why)
        try:
            payload = json.loads(proc.stdout.decode("utf-8"))
        except ValueError:
            self.fail("%s: missing or invalid JSON response" % why)
        self.assertEqual(expected, payload, "%s: wrong summary" % why)

    def expect_failure(self, proc, why):
        self.assertEqual(1, proc.returncode,
                         "%s: expected exit 1, got %d stdout=%r"
                         % (why, proc.returncode, proc.stdout))
        stdout = proc.stdout.decode("utf-8")
        self.assertEqual("", stdout.strip(),
                         "%s: payload leaked on stdout: %r" % (why, stdout))
        stderr = proc.stderr.decode("utf-8")
        self.assertTrue(stderr.strip(), "%s: missing diagnostic" % why)
        self.assertNotIn("Traceback", stderr,
                         "%s: stderr must not carry a traceback" % why)
        self.assertNotIn(str(SENTINEL), stderr,
                         "%s: stderr must not carry the payload" % why)

    def test_valid_batch_exits_zero_with_exact_totals(self):
        expected = {
            "requests": 10,
            "prompt_tokens": sum(SENTINEL + i for i in range(1, 11)),
            "completion_tokens": sum(3 * i for i in range(1, 11)),
            "cached_tokens": sum(7 * i for i in range(1, 11)),
            "uncached_tokens": sum(SENTINEL + i - 7 * i for i in range(1, 11)),
        }
        self.expect_success(self.run_cli(self.batch()), expected, "valid batch")

    def test_all_zero_token_counts_exit_zero(self):
        expected = {"requests": 10, "prompt_tokens": 0,
                    "completion_tokens": 0, "cached_tokens": 0,
                    "uncached_tokens": 0}
        self.expect_success(self.run_cli(self.batch(zeros=True)), expected,
                            "zero token counts are valid")

    def test_wrong_line_count_exits_one_without_payload(self):
        self.expect_failure(self.run_cli(self.batch(count=9)),
                            "nine lines")
        self.expect_failure(self.run_cli(self.batch(count=11)),
                            "eleven lines")
        self.expect_failure(self.run_cli([]),
                            "empty stdin")

    def test_inconsistent_cache_split_exits_one(self):
        line = self.record(1, 5, 0, 2, 4)  # 2 + 4 != 5
        self.expect_failure(self.run_cli(self.replace(0, line)),
                            "cache split")

    def test_boolean_fields_rejected(self):
        bool_completion = self.record(1, 5, True, 2, 3)
        self.expect_failure(self.run_cli(self.replace(0, bool_completion)),
                            "boolean completion_tokens")
        bool_cached = self.record(1, 1, 0, True, 0)
        self.expect_failure(self.run_cli(self.replace(0, bool_cached)),
                            "boolean cached_tokens")
        bool_request = json.dumps(json.loads(self.record(1, 5, 0, 2, 3)))
        bool_request = bool_request.replace('"request": 1', '"request": true')
        self.expect_failure(self.run_cli(self.replace(0, bool_request)),
                            "boolean request")

    def test_negative_token_count_exits_one(self):
        line = self.record(1, 5, 0, 6, -1)  # 6 + -1 == 5
        self.expect_failure(self.run_cli(self.replace(0, line)),
                            "negative uncached_tokens")

    def test_missing_field_exits_one_without_traceback(self):
        obj = json.loads(self.record(1, 5, 0, 2, 3))
        del obj["completion_tokens"]
        line = json.dumps(obj)
        self.expect_failure(self.run_cli(self.replace(0, line)),
                            "missing field")

    def test_request_order_enforced(self):
        self.expect_failure(self.run_cli(self.replace(2, self.record(1))),
                            "repeated request")
        self.expect_failure(self.run_cli(self.replace(0, self.record(2))),
                            "batch starting at request 2")

    def test_malformed_lines_exit_one(self):
        self.expect_failure(self.run_cli(self.batch() + [""]),
                            "trailing blank line")
        self.expect_failure(self.run_cli(
            self.replace(0, "[1, 2, 3]")),
            "json array line")
        self.expect_failure(self.run_cli(self.replace(0, "{not json")),
                            "syntax error line")
        nan_line = self.record(1, 5, 0, 2, 3).replace("5", "NaN")
        self.expect_failure(self.run_cli(self.replace(0, nan_line)),
                            "json NaN constant")

    def test_error_does_not_echo_input(self):
        line = self.record(1, SENTINEL, 0, 0, 1)
        self.expect_failure(self.run_cli(self.replace(0, line)), "private payload")

    def test_float_token_counts_rejected(self):
        line = self.record(1, 5.5, 0, 2.5, 3)
        self.expect_failure(self.run_cli(self.replace(0, line)),
                            "float prompt_tokens")


if __name__ == "__main__":
    unittest.main()
