# SPDX-License-Identifier: MIT
import json
import unittest
from pathlib import Path

from compare_auto_http import cache_pairs, compare


def load(name):
    return json.loads((Path(__file__).resolve().parents[1] / "results" / (name + ".json")).read_bytes())


class ArchivedRequests(unittest.TestCase):
    def setUp(self):
        self.args = load("resident-http"), load("auto-tail"), load("auto-http")

    def test_matched_outputs(self):
        rows = compare(*self.args)
        self.assertTrue(all(r["first_faster"] for r in rows.values()))
        self.assertEqual({k for k, r in rows.items() if r["same_response"]},
                         {"shell", "codice", "revisione", "dialogo", "lungo"})
        self.assertLess(rows["json"]["cpu_over_auto"], 1)

    def test_reject_input_change(self):
        self.args[2][0]["input_sha256"] = ""
        self.assertRaises(ValueError, compare, *self.args)

    def test_reject_duplicate(self):
        self.args[2].append(self.args[2][0])
        self.assertRaises(ValueError, compare, *self.args)

    def test_cache_pair(self):
        rows = load("cache-sweep")["requests"]
        self.assertAlmostEqual(cache_pairs(rows), 1.27520626)
        next(r for r in rows if r["label"] == "reuse-7-1-1")["cache"] = 0
        self.assertRaises(ValueError, cache_pairs, rows)
