# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_share import parse

class Share(unittest.TestCase):
    def setUp(self):
        self.rows = Path(__file__).with_name("share.txt").read_text().splitlines()

    def test_complete(self):
        runs, irq = parse(self.rows)
        self.assertEqual((len(runs), sum(irq)), (8, 7680))

    def test_reject(self):
        for kind, col, value in (("compare", 5, "1"), ("compare", 6, "0"),
                                 ("compare", 4, "nan"), ("compare", 3, "X"),
                                 ("chain", 6, "193"), ("chain", 5, "1535"),
                                 ("ledger", 1, "7679")):
            with self.subTest(kind=kind, column=col):
                rows = self.rows.copy()
                i = next(i for i, row in enumerate(rows) if row.startswith(kind))
                fields = rows[i].split()
                fields[col] = value
                rows[i] = " ".join(fields)
                with self.assertRaises(ValueError):
                    parse(rows)

if __name__ == "__main__":
    unittest.main()
