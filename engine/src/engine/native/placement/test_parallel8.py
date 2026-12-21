# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_parallel8 import read


class Trials(unittest.TestCase):
    def setUp(self):
        self.rows = Path(__file__).with_name('parallel8.txt').read_text().splitlines()

    def test_schedule(self):
        data = read(self.rows)
        self.assertEqual(list(map(len, data.values())), [32]*4)
        self.assertTrue(all(x[6] == 0 for x in data['S']+data['A']))
        self.assertEqual(data['A'][0][0], float(self.rows[8].split()[3]))

    def test_incomplete(self):
        for i in [0, 5, 6, 7, 8, 135, 136]:
            with self.assertRaises(ValueError):
                read(self.rows[:i]+self.rows[i+1:])

    def test_reject(self):
        for i, bad in [(8, 'match 1 A 10 nan 1 1 9 0 0'),
                       (9, 'match 1 S 10 5 1 2 9 1 4'),
                       (10, 'match 1 F 10 5 1 2 9 1 11'),
                       (136, 'ledger 900 5399')]:
            with self.assertRaises(ValueError):
                read(self.rows[:i]+[bad]+self.rows[i+1:])


if __name__ == '__main__':
    unittest.main()
