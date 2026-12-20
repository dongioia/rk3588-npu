# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_balance import parse, PATHS

class Balance(unittest.TestCase):
    def setUp(self):
        self.rows = Path(__file__).with_name("balance.txt").read_text().splitlines()

    def test_sweep(self):
        runs = parse(self.rows)
        self.assertEqual(len(runs), 24)
        self.assertEqual(len(PATHS), 16)
        self.assertTrue(all(len(r) == 16 for r in runs))

    def test_reject(self):
        for col, value in ((8, "1"), (5, "0"), (4, "nan"), (3, "15"), (7, "99999")):
            with self.subTest(column=col):
                rows = self.rows.copy()
                fields = rows[0].split()
                fields[col] = value
                rows[0] = " ".join(fields)
                with self.assertRaises(ValueError):
                    parse(rows)
        with self.assertRaises(ValueError):
            parse(self.rows[:-1])

if __name__ == "__main__":
    unittest.main()
