# SPDX-License-Identifier: GPL-2.0-only
import unittest
from banks import decode


def fixture():
    return [
        f'banks core={core} kick={i // 2 + 1} gen=1 edge={edge} ns={100*i} span=10 '
        f'cna=0/e coreop=0/e dpu=0/{pointer} rdma=0/e'
        for i in range(12)
        for edge, pointer in [('irq', '1000e') if i % 2 else ('start', 'e')]
        for core in range(3)
    ]


class BankTests(unittest.TestCase):
    def test_interleaved(self):
        pairs = decode(fixture())
        self.assertEqual(len(pairs), 15)
        self.assertEqual([r[:3] for r in pairs],
                         [(c, i, i+1) for c in range(3) for i in range(1, 6)])
        for _, _, _, old, new in pairs:
            self.assertEqual((old[5], new[5]), (0x1000e, 14))

    def test_parity(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            decode(rows, parity=True)
        counters = [1, 2, 4, 7, 9, 10]
        for j, k in reversed(list(enumerate(counters))):
            for i in range(6*j, 6*j+6):
                rows[i] = rows[i].replace(f'kick={j+1} ', f'kick={k} ')
        with self.assertRaises(ValueError):
            decode(rows)
        pairs = decode(rows, parity=True)
        self.assertEqual([b-a for _, a, b, _, _ in pairs], [1, 2, 3, 2, 1]*3)
        rows[18] = rows[18].replace('gen=1', 'gen=2')
        with self.assertRaises(ValueError):
            decode(rows, parity=True)

    def test_reject(self):
        rows = fixture()
        for bad in (rows[:-1], rows + rows[:1], rows[::-1]):
            with self.assertRaises(ValueError):
                decode(bad)
        for a, b in [('kick=2', 'kick=3'), ('gen=1', 'gen=2'), ('start', 'irq'),
                     ('ns=200', 'ns=102'), ('rdma=', 'missing=')]:
            bad = rows.copy()
            bad[6] = bad[6].replace(a, b)
            with self.assertRaises(ValueError):
                decode(bad)


if __name__ == '__main__':
    unittest.main()
