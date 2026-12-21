# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_time8 import read


class Timing(unittest.TestCase):
    def setUp(self):
        self.rows = Path(__file__).with_name('time8.txt').read_text().splitlines()

    def test_rounds(self):
        d = read(self.rows)
        self.assertEqual({k:len(v) for k,v in d.items()}, dict(A=32, S=32, C=32, D=32))
        self.assertEqual(d['A'][0], tuple(map(float, self.rows[7].split()[3:])))

    def test_incomplete(self):
        for i in [0, 6, 8, 134, 135]:
            with self.assertRaises(ValueError):
                read(self.rows[:i]+self.rows[i+1:])

    def test_bad_values(self):
        for i, bad in [(7, 'match 1 A nan 1'), (8, 'match 1 S 2 0'),
                       (9, 'match 1 C 1 1'), (135, 'ledger 711 9233')]:
            with self.assertRaises(ValueError):
                read(self.rows[:i]+[bad]+self.rows[i+1:])


if __name__ == '__main__':
    unittest.main()
