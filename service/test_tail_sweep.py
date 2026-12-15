# SPDX-License-Identifier: MIT
import io
import math
import struct
import unittest

from score_logits import compare
from tail_sweep import schedule, LENGTHS


def stream(*values):
    return io.BytesIO(struct.pack(f'<{len(values)}f', *values))


class TailTests(unittest.TestCase):
    def test_pairs(self):
        prompt = list(range(512))
        rows = list(schedule(prompt))
        self.assertEqual(len(rows), 62)
        self.assertEqual(rows[0], ('warm-0-0', prompt, 129, False))
        self.assertEqual(rows[-1], ('final-0-1', prompt, 129, True))
        for n in LENGTHS:
            pair = [r for r in rows if len(r[1]) == n]
            self.assertEqual(len(pair), 6)
            for i, (name, ids, limit, batch) in enumerate(pair):
                self.assertEqual(ids, prompt[:n])
                self.assertEqual(limit, 4)
                self.assertEqual(name, f'{n}-{i//2+1}-{int(batch)}')
            self.assertEqual([x[-1] for x in pair], [False, True, True, False, False, True]
                             if not LENGTHS.index(n) % 2 else [True, False, False, True, True, False])

    def test_known_kl(self):
        # Reference uniform, candidate 1/4 and 3/4.
        r = compare(stream(0, 0), stream(0, math.log(3)), 2, [0])
        self.assertAlmostEqual(r['mean_kl_ref_to_actual'], math.log(4/3)/2)
        self.assertEqual(r['top1_matches'], 0)
        self.assertEqual(r['target_hits'], [1, 0])
        self.assertAlmostEqual(r['perplexity'][1], 4, places=6)

    def test_offset_and_extreme(self):
        r = compare(stream(1001, 1000), stream(1, 0), 2, [0])
        self.assertEqual(r['mean_kl_ref_to_actual'], 0)
        r = compare(stream(0, 1000), stream(1000, 0), 2, [1])
        self.assertEqual(r['perplexity'], [1, None])
        self.assertEqual(r['mean_kl_ref_to_actual'], 1000)

    def test_reject_invalid(self):
        for values, target in [([1], 0), ([1, 2, 3], 0), ([math.nan, 2], 0),
                               ([1, math.inf], 0), ([1, 2], 2), ([1, 2], True)]:
            with self.assertRaises(ValueError):
                compare(stream(1, 2), stream(*values), 2, [target])
