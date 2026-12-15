# SPDX-License-Identifier: MIT
import io
import struct
import unittest
from check_conditioning import inspect, valid_length


class Conditioning(unittest.TestCase):
    def test_before_and_after_first_error(self):
        self.assertEqual(valid_length([1, 0, 1], [1, 1, 1]), 2)
        self.assertEqual(valid_length([0], [1]), 1)
        self.assertEqual(valid_length([1, 0], [1, 0]), 2)
        with self.assertRaises(ValueError):
            valid_length([], [1])

    def test_loss_excludes_wrong_history(self):
        raw = struct.pack('<6f', 0, 2, 1, 0, 0, 2)
        r = inspect(io.BytesIO(raw), [1, 0, 1], [1, 1, 1], 2, True)
        self.assertEqual((r['eligible'], r['hits'], r['excluded']), (2, 1, 1))
        self.assertEqual(len(r['target_nll']), 2)
        with self.assertRaises(ValueError):
            inspect(io.BytesIO(raw), [1, 0, 0], [1, 1, 1], 2, True)
