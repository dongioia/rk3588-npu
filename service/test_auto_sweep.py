# SPDX-License-Identifier: MIT
import unittest
from auto_sweep import schedule, verify, workloads


class AutoSweep(unittest.TestCase):
    def test_schedule(self):
        requests = list(schedule(list(range(512)), dict.fromkeys(workloads, [1])))
        self.assertEqual(len(requests), 40)
        rows = {}
        for label, ids, limit, mode, cache in requests:
            used = 131 if cache else 0
            if label.startswith('hit-'):
                self.assertEqual(ids[128:131], [303, 279, 8961])
            if 'manual-' in label:
                self.assertIs(mode, (len(ids)-used) % 128 >= 7)
            rows[label] = dict(text='answer', finish='length', usage=dict(
                completion_tokens=limit, prompt_tokens_details=dict(cached_tokens=used)))
        self.assertEqual(len(rows), 40)
        verify(rows)
        rows['hit-auto-6']['text'] = 'mismatch'
        with self.assertRaises(ValueError):
            verify(rows)
        rows['hit-auto-6']['text'] = 'answer'
        rows['hit-auto-7']['usage']['prompt_tokens_details']['cached_tokens'] = 128
        with self.assertRaises(ValueError):
            verify(rows)
