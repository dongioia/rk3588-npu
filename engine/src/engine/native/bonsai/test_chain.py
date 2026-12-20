# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_chain import parse

class Chain(unittest.TestCase):
    def setUp(self):
        self.rows=Path(__file__).with_name("chain.txt").read_text().splitlines()

    def test_paired(self):
        runs,irq=parse(self.rows)
        self.assertEqual(len(runs),8)
        self.assertEqual([sum(irq[k]) for k in "gh"],[30720,3840])

    def change(self,mode,column,value):
        i=next(i for i,row in enumerate(self.rows) if row.startswith("chain 0 0 "+mode+" "))
        row=self.rows[i].split()
        row[column]=str(value)
        self.rows[i]=" ".join(row)
        with self.assertRaises(ValueError):
            parse(self.rows)

    def test_extra_chain_irq(self):
        self.change("h",6,193)

    def test_changed_task_count(self):
        self.change("g",5,1535)

    def test_wrong_mode(self):
        self.change("h",3,"g")

    def test_clock_leak(self):
        self.change("g",9,1)

    def test_missing_wait(self):
        self.change("H",10,0)

    def test_numerics(self):
        self.rows[0]=self.rows[0][:-1]+"1"
        with self.assertRaises(ValueError):
            parse(self.rows)

    def test_truncated(self):
        with self.assertRaises(ValueError):
            parse(self.rows[:-1])

if __name__=="__main__":
    unittest.main()
