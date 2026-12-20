# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_lanes import parse

class Lanes(unittest.TestCase):
    def setUp(self):
        self.rows = Path(__file__).with_name("lanes.txt").read_text().splitlines()

    def test_rounds(self):
        self.assertEqual(len(parse(self.rows)), 8)

    def test_mismatch(self):
        self.rows[0] = self.rows[0][:-1] + "1"
        with self.assertRaises(ValueError):
            parse(self.rows)

    def test_mispaired(self):
        i = next(i for i, row in enumerate(self.rows) if row.startswith("lanes "))
        self.rows[i] = self.rows[i].replace(" R ", " T ")
        with self.assertRaises(ValueError):
            parse(self.rows)

    def test_wrong_ledger(self):
        self.rows[-1] = "ledger 7680 61440"
        with self.assertRaises(ValueError):
            parse(self.rows)

if __name__ == "__main__":
    unittest.main()
