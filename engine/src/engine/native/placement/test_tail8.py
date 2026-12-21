# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_tail8 import read, split, coverage


class Timing(unittest.TestCase):
    def setUp(self):
        self.marks = []
        for i in (0, 10, 20):
            self.marks.extend([i, i+10])
            for w in ([1, 2, 2, 5, 6, 8], [2, 3, 3, 6, 6, 9], [0, 1, 1, 2, 2, 7]):
                self.marks.extend(t+i for t in w)

    def test_clip_in_wait(self):
        self.assertEqual(split(24, 0, 31, self.marks), [0, 2, 3, 0, 2, 0, 0, 0, 6])

    def test_last_stripe_only(self):
        self.assertEqual(split(0, 0, 30, self.marks), [3, 9, 9, 6, 3, 0, 10, 10, 10])

    def test_union(self):
        self.assertEqual(coverage(24, self.marks), [0, 2, 5])

    def test_empty(self):
        self.assertEqual(split(33, 0, 30, self.marks), [0]*9)

    def test_missing_and_backwards(self):
        for bad in (self.marks[1:], self.marks[:4]+[7]+self.marks[5:]):
            with self.assertRaises(ValueError):
                split(1, 0, 30, bad)


class Capture(unittest.TestCase):
    def setUp(self):
        self.rows = Path(__file__).with_name('tail8.txt').read_text().splitlines()

    def test_schedule(self):
        data = read(self.rows)
        self.assertEqual(list(map(len, data.values())), [32]*4)
        for m, samples in data.items():
            for v in samples:
                self.assertAlmostEqual(v[6], sum(v[10:16]))
                self.assertAlmostEqual(v[13], v[22]+v[23])
                if m != 'T':
                    self.assertEqual(v[8], 0)

    def test_reject(self):
        for index in (0, 5, 6, 7, 9, 136):
            with self.assertRaises(ValueError):
                read(self.rows[:index]+self.rows[index+1:])
        for index, value in ((3, 'nan'), (10, '0'), (12, '-1'), (21, 'inf')):
            rows = self.rows.copy()
            fields = rows[9].split()
            fields[index] = value
            rows[9] = ' '.join(fields)
            with self.assertRaises(ValueError):
                read(rows)
