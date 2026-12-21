# SPDX-License-Identifier: AGPL-3.0-only
from unittest import TestCase
from budget import extract, log, summary


class Budget(TestCase):
    def setUp(self):
        self.lines=log.read_text().splitlines()
        self.runs=extract(self.lines)

    def test_scopes(self):
        table=list(summary(self.runs))
        self.assertEqual(len(table),8)
        row={r[0]:r[1:] for r in table}
        self.assertAlmostEqual(row['SmolLM2 135M'][0], 4.377, places=3)
        self.assertAlmostEqual(row['Inkling Unsloth'][0],173.307,places=3)
        self.assertAlmostEqual(row['Qwen3.5'][1]/5,row['Qwen3.5'][2])

    def test_missing_control(self):
        del self.runs['lxask'][0,0,1]
        with self.assertRaises(ValueError):
            list(summary(self.runs))

    def test_work(self):
        self.runs['Qwen3.5'][1,2,1][1]+=1
        with self.assertRaises(ValueError):
            list(summary(self.runs))

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            extract(self.lines*2)
