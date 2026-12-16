# SPDX-License-Identifier: MIT
import math
import unittest
from unittest.mock import patch

from paired_service import schedule, summarize


class Pairs(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(backend=backend, label=f"{kind}-{i}", first=1 + i, seconds=4 + i,
                          input_sha256=str(i), text_sha256=backend, output_tokens=16,
                          finish="length", cached=128 if kind == "reuse" else 0)
                     for backend in ("cpu", "rocket") for kind in ("novel", "repeat", "reuse", "reset")
                     for i in range(3)]

    def test_schedule(self):
        windows = [list(range(512)) for _ in range(32)]
        with self.assertRaises(ValueError):
            list(schedule(windows))
        with patch("paired_service.hashlib.sha256") as digest:
            from paired_service import INPUTS
            digest.return_value.hexdigest.return_value = INPUTS
            rows = list(schedule(windows))
        self.assertEqual(len(rows), 17)
        for i, (name, ids, n, cache) in enumerate(rows):
            if cache:
                self.assertEqual(rows[i - 1][1], ids[:128])
                self.assertTrue(rows[i - 1][0].startswith("seed-"))
            if name.startswith("repeat-"):
                self.assertEqual(ids, list(range(64)) * 4)

    def test_median_of_intervals(self):
        self.rows[0]["seconds"] = 10
        self.assertEqual(summarize(self.rows)["novel"]["cpu"],
                         dict(first=2, seconds=6, after_first=3))

    def test_invalid_pair(self):
        for index, field, value in [(0, "input_sha256", "bad"), (0, "seconds", math.inf),
                                     (6, "cached", 0), (6, "text_sha256", "changed"),
                                     (1, "output_tokens", 15), (1, "label", "novel-0")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                data = [dict(row) for row in self.rows]
                data[index][field] = value
                summarize(data)
