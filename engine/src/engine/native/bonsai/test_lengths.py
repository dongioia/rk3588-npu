# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_lengths import LENGTHS, parse

class Lengths(unittest.TestCase):
    def setUp(self):
        self.rows = Path(__file__).with_name("lengths.txt").read_text().splitlines()

    def test_pairs(self):
        runs, peak = parse(self.rows)
        self.assertEqual(len(runs), 24)
        for n in LENGTHS:
            self.assertEqual(sum(r["n"]==n for r in runs), 8)
        self.assertGreater(peak, 0)

    def test_reject(self):
        for prefix, col, value in (("copies 0",1,"1"), ("copies 48",1,"0"),
                                   ("input",3,"128"), ("profile",8,"1"),
                                   ("profile",1,"0"), ("verified",7,"0"),
                                   ("verified",4,"nan"), ("enter",3,"R"),
                                   ("banks",2,"61"), ("open",2,"1")):
            with self.subTest(prefix=prefix, column=col):
                rows = self.rows.copy()
                i = next(i for i,row in enumerate(rows) if row.startswith(prefix))
                fields = rows[i].split()
                fields[col] = value
                rows[i] = " ".join(fields)
                with self.assertRaises(ValueError):
                    parse(rows)
        with self.assertRaises(ValueError):
            parse(self.rows[:-1])

if __name__ == "__main__":
    unittest.main()
