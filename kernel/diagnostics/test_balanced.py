# SPDX-License-Identifier: GPL-2.0-only
"""Each accepted prefix can release at most one more 18-task batch."""
from pathlib import Path
import unittest

from banks import decode
from test_banks import fixture


class Balanced(unittest.TestCase):
    def test_replay(self):
        rows = Path(__file__).with_name('base8.txt').read_text().splitlines()
        for n in range(1, 7):
            pairs = decode(rows[:6*n], balanced_steps=n)
            self.assertEqual(len(pairs), 3*(n-1))
        self.assertEqual(len(rows), 36)

    def test_prefix(self):
        rows = [r.replace('1000e', 'e') for r in fixture()]
        for n in range(1, 7):
            self.assertEqual(len(decode(rows[:6*n], balanced_steps=n)), 3*(n-1))
            for bad in (rows[:6*n-1], rows[:6*n]+[rows[-1]]):
                with self.assertRaises(ValueError):
                    decode(bad, balanced_steps=n)
        for n in (0, 7):
            with self.assertRaises(ValueError):
                decode(rows, balanced_steps=n)
        with self.assertRaises(ValueError):
            decode(rows, parity=True, balanced_steps=6)

    def test_last_irq(self):
        rows = Path(__file__).with_name('mixed.txt').read_text().splitlines()
        self.assertEqual(len(decode(rows)), 15)
        with self.assertRaisesRegex(ValueError, 'status or bank'):
            decode(rows, balanced_steps=6)

    def test_registers(self):
        for value in ('0/1000e', '0/f', 'c/e', '0/0'):
            rows = [r.replace('1000e', 'e') for r in fixture()]
            rows[6] = rows[6].replace('rdma=0/e', 'rdma='+value)
            with self.assertRaises(ValueError):
                decode(rows, balanced_steps=6)


if __name__ == '__main__':
    unittest.main()
