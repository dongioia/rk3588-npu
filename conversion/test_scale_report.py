# SPDX-License-Identifier: MIT
import copy
import json
from pathlib import Path
import unittest
from scale_report import compare


class Replay(unittest.TestCase):
    def setUp(self):
        self.ref = json.loads(Path(__file__).with_name("scale_probe.json").read_bytes())

    def test_order(self):
        rows = compare(self.ref, self.ref[::-1])
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(v["reduction"] > 0 for v in rows.values()))

    def test_wrong_source(self):
        changed = copy.deepcopy(self.ref)
        changed[0]["source_sha256"] = "0" * 64
        self.assertRaises(ValueError, compare, self.ref, changed)

    def test_invalid_samples(self):
        for key, value in (("name", "unexpected"), ("k", -1), ("native_sha256", "0" * 64),
                           ("fitted", float("nan")), ("energy", 0), ("improved_rows", 0)):
            changed = copy.deepcopy(self.ref)
            changed[0]["samples"][0][key] = value
            self.assertRaises(ValueError, compare, self.ref, changed)
