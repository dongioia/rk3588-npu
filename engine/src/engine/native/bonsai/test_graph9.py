# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_graph9 import parse, MODES

class Graph9(unittest.TestCase):
    def setUp(self):
        self.rows = Path(__file__).with_name("graph9-share.txt").read_text().splitlines()

    def test_paired(self):
        runs, peak = parse(self.rows)
        self.assertEqual(len(runs), 4)
        self.assertTrue(all(set(r) == set(MODES) for r in runs))
        self.assertGreater(peak, 0)

    def test_reject(self):
        for prefix, col, value in (("verified", 7, "0"), ("verified", 4, "nan"),
                                   ("verified", 8, "9000000000000"),
                                   ("enter", 3, "H"), ("bank", 2, "61"),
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
