# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_memory import parse

class Replay(unittest.TestCase):
    def setUp(self):
        self.rows = Path(__file__).with_name("memory.txt").read_text().splitlines()

    def test_pairs(self):
        runs, workers = parse(self.rows)
        self.assertEqual(len(runs), 8)
        for m in "WE":
            for order in range(2):
                self.assertEqual(sum((x, y) == (m, order) for x, y, _ in workers), 12)

    def test_bad_warmup(self):
        self.rows[0] = self.rows[0][:-1] + "1"
        with self.assertRaises(ValueError):
            parse(self.rows)

    def test_duplicate_worker(self):
        i = next(i for i, row in enumerate(self.rows) if row.startswith("memory "))
        self.rows[i+1] = self.rows[i]
        with self.assertRaises(ValueError):
            parse(self.rows)

    def test_missing_event(self):
        i = next(i for i, row in enumerate(self.rows) if row.startswith("memory "))
        self.rows[i] = self.rows[i].rsplit(" ", 1)[0] + " 0"
        with self.assertRaises(ValueError):
            parse(self.rows)

    def test_wrong_ledger(self):
        self.rows[-1] = "ledger 1920 15360"
        with self.assertRaises(ValueError):
            parse(self.rows)

if __name__ == "__main__":
    unittest.main()
