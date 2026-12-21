# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_graph8 import read, pairs


class Graph(unittest.TestCase):
    def setUp(self):
        self.lines = Path(__file__).with_name('graph8.txt').read_text().splitlines()

    def test_rounds(self):
        results = read(self.lines)
        for i, (groups, _, rows) in results.items():
            self.assertEqual(len(rows), 4)
            self.assertEqual(len(list(pairs(rows))), 2)
            self.assertEqual(sum(sum(g[2::2]) for g in groups), (628, 645)[i])
            for _, r in rows:
                self.assertAlmostEqual(r[2], r[0]+r[1])
                self.assertAlmostEqual(r[5], r[3]+r[4])
                self.assertAlmostEqual(r[9]*r[0], 128000)
                self.assertAlmostEqual(r[10]*r[1], 8000)

    def test_missing(self):
        for i in range(len(self.lines)):
            with self.assertRaises(ValueError):
                read(self.lines[:i]+self.lines[i+1:])

    def test_bad_evidence(self):
        for i, k, v in [(1,3,'110'),(1,1,'18'),(4,12,'0'),(6,3,'nan'),
                        (6,13,'27'),(8,10,'1'),(8,8,'2'),(8,9,'0'),(-1,2,'971')]:
            lines = self.lines.copy()
            f = lines[i].split()
            f[k] = v
            lines[i] = ' '.join(f)
            with self.assertRaises(ValueError):
                read(lines)

    def test_reversed_pair(self):
        self.assertEqual(list(pairs([('A',[2]),('C',[1]),('C',[1]),('A',[2])])),[[-50],[-50]])
