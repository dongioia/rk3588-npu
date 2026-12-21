# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_columns8 import columns, read, ORDER, intervals


class Windows(unittest.TestCase):
    def setUp(self):
        self.marks = []
        for i in (0, 10, 20):
            self.marks.extend([i, i+10])
            for j in (1, 3, 2):
                self.marks.extend([i+j, i+j+1, i+4, i+5, i+6, i+7])
        self.stamps = [192]+4*[14, 15, 24, 26]

    def test_boundaries(self):
        self.assertEqual(columns('B', 14, 26, self.marks, self.stamps), [1,2,0,-5,0,0])

    def test_early_or_missing(self):
        for i, bad in [(0, 288), (1, 13), (15, 23), (7, 27), (12, 27)]:
            stamps = self.stamps.copy()
            stamps[i] = bad
            with self.assertRaises(ValueError):
                columns('B', min(stamps[1::4]), 26, self.marks, stamps)
        with self.assertRaises(ValueError):
            columns('B', 14, 26, self.marks, self.stamps[:-1])

    def test_intervals(self):
        self.assertEqual(intervals([([1], [2])]*32), (50.,50.,.5))
        with self.assertRaises(ValueError):
            intervals([([1], [2])]*31)

    def test_balance(self):
        self.assertEqual(len(set(a+b for row in ORDER for a,b in zip(row,row[1:]))), 12)
        for column in zip(*ORDER):
            self.assertEqual(set(column), set('ATBC'))


class Capture(unittest.TestCase):
    def setUp(self):
        self.rows = Path(__file__).with_name('columns8.txt').read_text().splitlines()

    def test_schedule(self):
        data = read(self.rows)
        self.assertEqual(list(map(len, data.values())), [32]*4)
        self.assertEqual([len(x[0]) for x in data.values()], [6,14,20,20])

    def test_reject(self):
        for index in (0, 5, 6, 7, 9, 136):
            with self.assertRaises(ValueError):
                read(self.rows[:index]+self.rows[index+1:])
        for index, value in ((3, 'nan'), (10, '0'), (12, '-1'), (21, 'inf'),
                             (72, '192'), (87, '0')):
            rows = self.rows.copy()
            fields = rows[10].split()
            fields[index] = value
            rows[10] = ' '.join(fields)
            with self.assertRaises(ValueError):
                read(rows)
