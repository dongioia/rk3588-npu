# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from runtime.placement_group import costs, intervals

class PlacementGroup(unittest.TestCase):
    def test_sizes(self):
        rows=list(costs())
        self.assertEqual(tuple(map(sum,zip(*(r[1:] for r in rows)))),
                         (1000,900,1600,2.625))

    def test_profile(self):
        lines=(Path(__file__).parent/'runtime/intervals.txt').read_text().splitlines()
        data=intervals(lines)
        for mode, samples in data.items():
            self.assertEqual(len(samples),4)
            self.assertTrue(all((5 in s)==(mode=='paired') for s in samples))
        with self.assertRaises(AssertionError):
            intervals(lines[5:]+lines[:5])
        with self.assertRaises(AssertionError):
            intervals(lines+[lines[-1]])
