#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Regression tests for the G1 draft-0 IRQ gate (service/check_g1_irq.py).

The gate is exercised only as a CLI, exactly as its contract states: two
files on the command line, process.json then the stderr log of the same run.
It is launched as `sys.executable -IB <gate> <process.json> <stderr>` in a
throwaway directory, with a timeout. Nothing is imported from the module and
its source is never read: assertions cover the exit code and, for failures,
the presence of a diagnostic on stderr.

Positive cases pin rc 0; negative cases pin rc 1, so a variant that always
exits 0 or always exits 1 cannot pass this file.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

GATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_g1_irq.py")
TIMEOUT_S = 30


def v10_line(jobs, tasks, batched, master=1):
    return "V10_N2_NATIVE master=%d jobs=%d tasks=%d batched_jobs=%d\n" % (
        master, jobs, tasks, batched)


def v812_line(submits=0, stages=2, cpu=7):
    return "V812_GQA_COUNTS submits=%d stages=%d cpu=%d\n" % (submits, stages, cpu)


def record_json(rc=0, deltas=(0, 0, 0, 0, 0, 0, 0, 7)):
    return json.dumps({"rc": rc, "irq_per_cpu": list(deltas)})


def cpu7_only(jobs):
    """Eight deltas: only CPU7 carries a delta, equal to jobs."""
    return (0, 0, 0, 0, 0, 0, 0, jobs)


NOISE = ("[noise] preflight cpu=3 submits=17 stages=99 jobs=999 rc=1\n"
         "[noise] unrelated line 2026-12-11T08:50:00\n")


class G1IRQGateTest(unittest.TestCase):

    def run_gate(self, process_text=None, stderr_text=None,
                 process_name="process.json", stderr_name="stderr"):
        """Write the two files, run the CLI, return CompletedProcess."""
        tmp = tempfile.mkdtemp(prefix="g1irq-")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        process_path = os.path.join(tmp, process_name)
        stderr_path = os.path.join(tmp, stderr_name)
        if process_text is not None:
            with open(process_path, "w", encoding="utf-8") as fh:
                fh.write(process_text)
        if stderr_text is not None:
            with open(stderr_path, "w", encoding="utf-8") as fh:
                fh.write(stderr_text)
        try:
            return subprocess.run([sys.executable, "-IB", GATE, process_path,
                                   stderr_path],
                                  cwd=tmp, capture_output=True, text=True,
                                  timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self.fail("gate did not finish within %d s" % TIMEOUT_S)

    def assert_ok(self, process_text, stderr_text):
        proc = self.run_gate(process_text, stderr_text)
        self.assertEqual(proc.returncode, 0,
                         "expected exit 0, got %d\nstderr=%r" % (
                             proc.returncode, proc.stderr))
        return proc

    def assert_refused(self, process_text, stderr_text, **kw):
        proc = self.run_gate(process_text, stderr_text, **kw)
        self.assertEqual(proc.returncode, 1,
                         "expected exit 1, got %d\nstdout=%r" % (
                             proc.returncode, proc.stdout))
        self.assertTrue(proc.stderr.strip(),
                        "exit 1 must carry a diagnostic on stderr")
        return proc

    # --- positive: the contract case -----------------------------------------

    def test_valid_batched_run_exits_zero(self):
        # J=42 > 0, 0<=B=8<=J, T=60 >= J+B=50, B!=0 and T!=J.
        proc = self.assert_ok(
            record_json(deltas=cpu7_only(42)),
            NOISE + v10_line(42, 60, 8) + v812_line() + NOISE)
        self.assertEqual(proc.returncode, 0)

    def test_valid_unbatched_run_exits_zero(self):
        # B=0 iff T==J (both 5); counters are not required to be equal.
        self.assert_ok(record_json(deltas=cpu7_only(5)),
                       v10_line(5, 5, 0) + v812_line(stages=0))

    def test_valid_tasks_well_above_jobs_exits_zero(self):
        # T >> J+B is allowed: no equality demanded among the counters.
        self.assert_ok(record_json(rc=0, deltas=cpu7_only(9)),
                       v10_line(9, 400, 3) + v812_line(submits=0, stages=12))

    # --- negative: rc and irq_per_cpu ----------------------------------------

    def test_nonzero_rc_exits_one(self):
        self.assert_refused(record_json(rc=1, deltas=cpu7_only(42)),
                            NOISE + v10_line(42, 60, 8) + v812_line())

    def test_missing_rc_exits_one(self):
        body = json.dumps({"irq_per_cpu": list(cpu7_only(42))})
        self.assert_refused(body, v10_line(42, 60, 8) + v812_line())

    def test_cpu7_delta_different_from_jobs_exits_one(self):
        self.assert_refused(record_json(deltas=(0, 0, 0, 0, 0, 0, 0, 41)),
                            v10_line(42, 60, 8) + v812_line())

    def test_nonzero_delta_on_cpu0_to_cpu6_exits_one(self):
        self.assert_refused(record_json(deltas=(0, 0, 1, 0, 0, 0, 0, 42)),
                            v10_line(42, 60, 8) + v812_line())

    def test_negative_irq_delta_exits_one(self):
        self.assert_refused(record_json(deltas=(0, 0, 0, 0, 0, 0, -1, 42)),
                            v10_line(42, 60, 8) + v812_line())

    def test_boolean_irq_value_exits_one(self):
        body = json.dumps({"rc": 0, "irq_per_cpu": [0, 0, 0, 0, 0, 0, 0, True]})
        self.assert_refused(body, v10_line(1, 1, 0) + v812_line())

    def test_non_integer_irq_value_exits_one(self):
        body = json.dumps({"rc": 0, "irq_per_cpu": [0, 0, 0, 0, 0, 0, 0, 7.0]})
        self.assert_refused(body, v10_line(7, 7, 0) + v812_line())

    def test_wrong_irq_entry_count_exits_one(self):
        body = json.dumps({"rc": 0, "irq_per_cpu": [0, 0, 0, 0, 0, 0, 7]})
        self.assert_refused(body, v10_line(7, 7, 0) + v812_line())

    def test_missing_irq_per_cpu_exits_one(self):
        self.assert_refused(json.dumps({"rc": 0}),
                            v10_line(7, 7, 0) + v812_line())

    # --- negative: marker lines and their counters ---------------------------

    def test_duplicate_native_line_exits_one(self):
        self.assert_refused(record_json(deltas=cpu7_only(42)),
                            v10_line(42, 60, 8) + v10_line(42, 60, 8) +
                            v812_line())

    def test_duplicate_counts_line_exits_one(self):
        # Two V812_GQA_COUNTS lines, each well-formed on its own: exactly one
        # marker line is required, so the run record is refused.
        self.assert_refused(record_json(deltas=cpu7_only(42)),
                            v10_line(42, 60, 8) +
                            v812_line() + v812_line(stages=3) + NOISE)

    def test_missing_counts_line_exits_one(self):
        self.assert_refused(record_json(deltas=cpu7_only(42)),
                            NOISE + v10_line(42, 60, 8))

    def test_native_master_not_one_exits_one(self):
        self.assert_refused(record_json(deltas=cpu7_only(42)),
                            v10_line(42, 60, 8, master=0) + v812_line())

    def test_native_jobs_not_positive_exits_one(self):
        self.assert_refused(record_json(deltas=cpu7_only(0)),
                            v10_line(0, 0, 0) + v812_line())

    def test_native_batched_above_jobs_exits_one(self):
        self.assert_refused(record_json(deltas=cpu7_only(3)),
                            v10_line(3, 8, 5) + v812_line())

    def test_native_tasks_below_jobs_plus_batched_exits_one(self):
        self.assert_refused(record_json(deltas=cpu7_only(10)),
                            v10_line(10, 12, 4) + v812_line())

    def test_native_batched_zero_with_tasks_above_jobs_exits_one(self):
        # B==0 must imply T==J.
        self.assert_refused(record_json(deltas=cpu7_only(10)),
                            v10_line(10, 12, 0) + v812_line())

    def test_native_batched_positive_with_tasks_equal_jobs_exits_one(self):
        # B!=0 must imply T!=J.
        self.assert_refused(record_json(deltas=cpu7_only(10)),
                            v10_line(10, 10, 4) + v812_line())

    def test_non_decimal_counter_value_exits_one(self):
        self.assert_refused(record_json(deltas=cpu7_only(7)),
                            v10_line(7, 7, 0) +
                            "V812_GQA_COUNTS submits=0 stages=2.5 cpu=7\n")

    def test_counts_submits_not_zero_exits_one(self):
        self.assert_refused(record_json(deltas=cpu7_only(7)),
                            v10_line(7, 7, 0) + v812_line(submits=1))

    def test_counts_cpu_not_seven_exits_one(self):
        self.assert_refused(record_json(deltas=cpu7_only(7)),
                            v10_line(7, 7, 0) + v812_line(cpu=6))

    def test_counts_negative_stages_exits_one(self):
        self.assert_refused(record_json(deltas=cpu7_only(7)),
                            v10_line(7, 7, 0) +
                            "V812_GQA_COUNTS submits=0 stages=-1 cpu=7\n")

    # --- negative: unreadable or malformed inputs ----------------------------

    def test_malformed_json_exits_one(self):
        self.assert_refused("{rc: 0, irq_per_cpu: [0", v10_line(7, 7, 0) +
                            v812_line())

    def test_json_not_an_object_exits_one(self):
        self.assert_refused("[0, 7]", v10_line(7, 7, 0) + v812_line())

    def test_missing_process_file_exits_one(self):
        self.assert_refused(None, v10_line(7, 7, 0) + v812_line(),
                            process_name="absent-process.json")

    def test_missing_stderr_file_exits_one(self):
        self.assert_refused(record_json(deltas=cpu7_only(7)), None,
                            stderr_name="absent-stderr")


if __name__ == "__main__":
    unittest.main(verbosity=2)
