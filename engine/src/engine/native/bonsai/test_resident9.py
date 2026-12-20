# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_resident9 import parse

class Resident9(unittest.TestCase):
    def setUp(self):
        self.rows = Path(__file__).with_name("resident9.txt").read_text().splitlines()

    def test_pairs(self):
        runs, peak = parse(self.rows)
        self.assertEqual(len(runs), 4)
        self.assertTrue(all(set(r) == {"H","R"} for r in runs))
        self.assertGreater(peak, 0)

    def test_reject(self):
        for prefix, col, value in (("copies 0", 1, "1"), ("copies 48", 1, "0"),
                                   ("verified", 7, "0"), ("verified", 4, "nan"),
                                   ("enter", 3, "R"), ("banks", 2, "61"),
                                   ("final", 1, "199"), ("open", 2, "1")):
            with self.subTest(prefix=prefix, column=col):
                rows = self.rows.copy()
                i = next(i for i, row in enumerate(rows) if row.startswith(prefix))
                fields = rows[i].split()
                fields[col] = value
                rows[i] = " ".join(fields)
                with self.assertRaises(ValueError):
                    parse(rows)
        with self.assertRaises(ValueError):
            parse(self.rows[:-1])

if __name__ == "__main__":
    unittest.main()
