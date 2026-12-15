# SPDX-License-Identifier: MIT
"""Regressione tests per service/check_g1_ids.py.

Il CLI sotto scare e la CLI sotto scare sempre 0 or sempre 1.
The program is only run as a subprocess (sys.executable -IB): no import,
no source introspection, only exit code assertions and stderr presence.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CLI = str(Path(__file__).resolve().parent / "check_g1_ids.py")
TIMEOUT = 20


def write_json(tmpdir, name, payload):
    path = Path(tmpdir) / name
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return str(path)


def sample(draft=0, emitted=None, committed=None, drop=None):
    obj = {}
    if emitted is not None:
        obj["emitted_ids"] = emitted
    if committed is not None:
        obj["committed_ids"] = committed
    if drop != "draft":
        obj["draft"] = draft
    if drop == "committed":
        obj.pop("committed_ids", None)
    if drop == "emitted":
        obj.pop("emitted_ids", None)
    return {"samples": [obj]}


class CheckG1IdsTests(unittest.TestCase):
    def run_cli(self, reference, result_obj_or_text):
        with tempfile.TemporaryDirectory() as tmpdir:
            ref = write_json(tmpdir, "reference.json", reference)
            res = Path(tmpdir) / "result.json"
            if isinstance(result_obj_or_text, str):
                res.write_text(result_obj_or_text, encoding="utf-8")
            else:
                res = write_json(tmpdir, "result.json", result_obj_or_text)
            return subprocess.run(
                [sys.executable, "-IB", CLI, ref, str(res)],
                capture_output=True, text=True, timeout=TIMEOUT,
            )

    # Positive: a conforming run must exit 0.
    def test_matching_ids_draft_zero_exits_0(self):
        proc = self.run_cli([7, 3, 9, 11],
                            sample(emitted=[7, 3, 9, 11],
                                   committed=[7, 3, 9, 11]))
        self.assertEqual(proc.returncode, 0,
                         msg="stderr=" + proc.stderr)

    def test_single_id_and_zero_id_exits_0(self):
        proc = self.run_cli([0], sample(emitted=[0], committed=[0]))
        self.assertEqual(proc.returncode, 0, msg="stderr=" + proc.stderr)

    # Negative: a version that always exits 0 must be caught here.
    def test_emitted_mismatch_exits_1(self):
        proc = self.run_cli([7, 3, 9], sample(emitted=[7, 3, 8],
                                              committed=[7, 3, 9]))
        self.assertEqual(proc.returncode, 1, msg="stdout=" + proc.stdout)
        self.assertTrue(proc.stderr.strip())

    def test_committed_mismatch_exits_1(self):
        proc = self.run_cli([7, 3, 9], sample(emitted=[7, 3, 9],
                                              committed=[9, 3, 7]))
        self.assertEqual(proc.returncode, 1, msg="stdout=" + proc.stdout)
        self.assertTrue(proc.stderr.strip())

    def test_reordered_emitted_exits_1(self):
        proc = self.run_cli([1, 2, 3], sample(emitted=[3, 2, 1],
                                              committed=[1, 2, 3]))
        self.assertEqual(proc.returncode, 1, msg="stdout=" + proc.stdout)

    # Negative: emitted_ids and committed_ids agree with each other but both
    # differ from the reference, so a CLI that ignores the reference argument
    # (only cross-checking the two lists) must still be caught here.
    def test_ids_agree_with_each_but_differ_from_reference_exits_1(self):
        proc = self.run_cli([7, 3, 9], sample(emitted=[4, 4, 4],
                                             committed=[4, 4, 4]))
        self.assertEqual(proc.returncode, 1, msg="stdout=" + proc.stdout)
        self.assertTrue(proc.stderr.strip())

    def test_draft_nonzero_exits_1(self):
        proc = self.run_cli([4], sample(draft=1, emitted=[4], committed=[4]))
        self.assertEqual(proc.returncode, 1, msg="stdout=" + proc.stdout)
        self.assertTrue(proc.stderr.strip())

    def test_missing_key_exits_1(self):
        proc = self.run_cli([4], sample(emitted=[4], committed=[4],
                                        drop="committed"))
        self.assertEqual(proc.returncode, 1, msg="stdout=" + proc.stdout)

    # Negative: contract validation on ids and structure.
    def test_empty_id_list_exits_1(self):
        proc = self.run_cli([], sample(emitted=[], committed=[]))
        self.assertEqual(proc.returncode, 1, msg="stdout=" + proc.stdout)

    def test_boolean_id_exits_1(self):
        proc = self.run_cli([1, True], sample(emitted=[1, True],
                                              committed=[1, True]))
        self.assertEqual(proc.returncode, 1, msg="stdout=" + proc.stdout)

    def test_negative_id_exits_1(self):
        proc = self.run_cli([-1], sample(emitted=[-1], committed=[-1]))
        self.assertEqual(proc.returncode, 1, msg="stdout=" + proc.stdout)

    def test_wrong_sample_count_exits_1(self):
        proc = self.run_cli([1], {"samples": []})
        self.assertEqual(proc.returncode, 1, msg="stdout=" + proc.stdout)
        proc = self.run_cli([1], {"samples": [
            {"draft": 0, "emitted_ids": [1], "committed_ids": [1]},
            {"draft": 0, "emitted_ids": [1], "committed_ids": [1]},
        ]})
        self.assertEqual(proc.returncode, 1, msg="stdout=" + proc.stdout)

    def test_malformed_json_exits_1(self):
        proc = self.run_cli([1], "{not json")
        self.assertEqual(proc.returncode, 1, msg="stdout=" + proc.stdout)
        self.assertTrue(proc.stderr.strip())

    def test_result_not_object_exits_1(self):
        proc = self.run_cli([1], "[1, 2, 3]")
        self.assertEqual(proc.returncode, 1, msg="stdout=" + proc.stdout)

    # Positive again: a version that always exits 1 is caught by the
    # exit-0 assertions above; this one doubles the guard on clean input.
    def test_clean_run_no_stderr(self):
        proc = self.run_cli([5, 6], sample(emitted=[5, 6], committed=[5, 6]))
        self.assertEqual(proc.returncode, 0, msg="stderr=" + proc.stderr)
        self.assertEqual(proc.stderr, "")


if __name__ == "__main__":
    unittest.main()
