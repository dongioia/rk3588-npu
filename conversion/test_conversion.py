# SPDX-License-Identifier: MIT
import unittest
import numpy as np
from convert_layer import PLAN, quantize
from verify_layer import decode, check_native


class Codec(unittest.TestCase):
    def test_signed_extremes(self):
        for bits in (4, 8):
            low = -(1 << (bits - 1))
            span = np.arange(low, -low, dtype=np.int16).astype(np.int8)
            offset = (span.astype(np.int16) - low).astype(np.uint8)
            raw = offset if bits == 8 else offset[::2] | (offset[1::2] << 4)
            np.testing.assert_array_equal(decode(raw.view("<i4")[None, :], bits)[0], span)

    def test_reject_bad_word(self):
        self.assertRaises(ValueError, decode, np.zeros((1, 4), dtype=np.int8), 4)
        self.assertRaises(ValueError, decode, np.zeros((1, 4), dtype=np.int32), 3)

    def test_wrong_native_bytes(self):
        codes = np.ones((64, 32), dtype=np.int8)
        def zero(k, n, src, dst):
            import ctypes
            ctypes.memset(dst, 0, k*n//2)
            return 0
        self.assertRaises(ValueError, check_native, codes, zero)

    def test_count(self):
        self.assertEqual(sum(n * k for _, n, k in PLAN.values()), 112885760)


class Encoder(unittest.TestCase):
    def test_rounding_and_zero(self):
        import torch
        for bits in (4, 8):
            limit = (1 << (bits - 1)) - 1
            row = [-limit, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, limit]
            w = torch.tensor([row, [0.] * 8])
            packed, scale, _ = quantize(w, bits)
            np.testing.assert_array_equal(scale.numpy(), [[1.], [1.]])
            np.testing.assert_array_equal(decode(packed.numpy(), bits),
                                          [[-limit, -2, -2, 0, 0, 2, 2, limit], [0]*8])

    def test_invalid_source(self):
        import torch
        for w in (torch.zeros(2, 7), torch.full((2, 8), float("nan")), torch.zeros(0, 8)):
            self.assertRaises(ValueError, quantize, w, 4)
