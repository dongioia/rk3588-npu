# SPDX-License-Identifier: MIT
import unittest
from replay_lookup import proposer, replay, summary


class Lookup(unittest.TestCase):
    def test_only_known_tokens(self):
        p = proposer('r05')
        history = [1, 2, 1, 2]
        self.assertEqual(p(history, 4), [1, 2])
        history.extend([1, 2])
        self.assertEqual(p(history, 4), [1, 2, 1])
        self.assertEqual(p(history, 2), [1])
        self.assertEqual(p(history, 1), [])

    def test_strict_minimum(self):
        self.assertEqual(proposer('strict')(list(range(7))*2, 4), [])
        self.assertEqual(proposer('strict')(list(range(8))*2, 4), [0, 1, 2])
        self.assertEqual(proposer('r05')([1, 2, 248044, 1, 2], 4), [])

    def test_rejection_commits_correction(self):
        self.assertEqual(replay([1, 2, 3, 4, 5, 1], [2, 3, 9], 'r05'), [[2, 1, 2]])
        self.assertEqual(replay([1, 2, 3, 4, 5, 1], [2, 0, 9], 'r05'),
                         [[2, 0, 1], [1, 0, 1]])

    def test_accounting(self):
        for result in summary([([1, 2]*10, [1, 2]*9)]).values():
            self.assertEqual(result['rounds'] + result['accepted'], 17)
            self.assertGreaterEqual(result['physical_rows'], 17)
