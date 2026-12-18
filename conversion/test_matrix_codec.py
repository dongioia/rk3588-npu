# SPDX-License-Identifier: MIT
import unittest
import numpy as np
from matrix_codec import blocks
from verify_layer import decode


class MatrixCodec(unittest.TestCase):
    def test_strided_last_block(self):
        for bits in (4, 8):
            x = np.arange(129 * 32, dtype=np.float32).reshape(129, 32)[:, ::2]
            x[0] = 0
            pieces = list(blocks(x, bits))
            self.assertEqual([start for start, _, _ in pieces], [0, 128])
            for start, words, scale in pieces:
                q = decode(words, bits)
                values = x[start:start + len(words)]
                self.assertTrue(np.all(np.abs(q * scale - values) <= 0.50001 * scale))
                self.assertTrue(np.all(scale > 0))

    def test_invalid_inputs(self):
        for x in (np.zeros((2, 7)), np.full((1, 8), np.inf), np.zeros((0, 8))):
            with self.assertRaises(ValueError):
                list(blocks(x, 4))
