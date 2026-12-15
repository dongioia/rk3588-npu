# SPDX-License-Identifier: MIT
import unittest

from cache_sweep import check, schedule


class CacheSweep(unittest.TestCase):
    def test_schedule(self):
        rows = list(schedule(list(range(512))))
        self.assertEqual(len(rows), 86)
        for start in range(1, 85, 3):
            prime, probe, cold = rows[start:start+3]
            self.assertEqual(prime[1:], (list(range(128)), 1, False, False))
            self.assertEqual(probe[1:4], cold[1:4])
            self.assertFalse(cold[4])
            if probe[0].startswith('reuse-'):
                self.assertEqual(probe[1][:128], prime[1])
                self.assertTrue(probe[4])
                self.assertIn(len(probe[1])-128, (6, 7, 8, 16))
            else:
                self.assertFalse(probe[4] and len(probe[1]) > 128 and probe[1][:128] == prime[1])

    def test_checks(self):
        def sample(label, n):
            return dict(label=label, text='x', finish='length', usage=dict(
                prompt_tokens=135, completion_tokens=4,
                prompt_tokens_details=dict(cached_tokens=n)))
        hit, cold = sample('reuse-7-1-1', 128), sample('cold-7-1-1', 0)
        check(hit, cold)
        check(cold)
        for label, n in [('probe-changed', 128), ('reuse-7-1-1', 0), ('reuse-7-1-1', 127)]:
            with self.assertRaises(ValueError):
                check(sample(label, n))
        with self.assertRaises(ValueError):
            check(hit, dict(cold, text='different'))
