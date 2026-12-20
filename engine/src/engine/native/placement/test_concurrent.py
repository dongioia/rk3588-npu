# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_concurrent import read,metrics,paired

class Trials(unittest.TestCase):
    def setUp(self):
        self.rows=Path(__file__).with_name('concurrent.txt').read_text().splitlines()

    def test_orders_and_warmup(self):
        data=read(self.rows)
        for series in data.values():
            self.assertEqual(len(series),30)
            self.assertLessEqual(metrics(series)[0],metrics(series)[1])
            self.assertEqual(paired(series,series),(0,0,0,0))

    def test_bad_trace(self):
        for row,col,replacement in [(0,1,'nan'),(1,2,'0'),(6,3,'1'),(8,3,'inf'),
                                    (8,7,'1'),(9,2,'A'),(10,8,'10000'),(11,9,'99'),
                                    (12,4,'-1'),(13,7,'nan'),(-1,1,'929'),(-1,2,'10043')]:
            lines=self.rows.copy()
            fields=lines[row].split()
            fields[col]=replacement
            lines[row]=' '.join(fields)
            with self.subTest(row=row,col=col),self.assertRaises(ValueError):
                read(lines)

    def test_missing(self):
        with self.assertRaises(ValueError):
            read(self.rows[1:])

if __name__=='__main__':
    unittest.main()
