# SPDX-License-Identifier: GPL-2.0-only
"""Check all starts and IRQs, including the unpaired final IRQ."""
import unittest
from pathlib import Path

from banks import ROW, decode


class Mixed(unittest.TestCase):
    def test_six_chains(self):
        lines = Path(__file__).with_name('mixed.txt').read_text().splitlines()
        pairs = decode(lines)
        self.assertEqual(len(pairs), 15)
        for core, kick, _, irq, start in pairs:
            self.assertEqual(irq, start, (core, kick))
        counts = [0, 0, 0]
        for line in lines:
            row = ROW.fullmatch(line.partition('banks core=')[2])
            core, kick = map(int, row.groups()[:2])
            status = tuple(int(v, 16) for v in row.groups()[6:])
            # Compare the documented EXECUTER and POINTER bits separately.
            banks = tuple((v >> 16) & 1 for v in status[1::2])
            self.assertTrue(all(v & 1 == 0 for v in status[1::2]))
            final = counts[core] == 11
            self.assertEqual(banks, (1, 1, 0, 0) if final else (0,)*4,
                             (core, kick))
            self.assertEqual(status[::2], (12, 12, 0, 0) if final else (0,)*4)
            counts[core] += 1
        self.assertEqual(counts, [12]*3)


if __name__ == '__main__':
    unittest.main()
