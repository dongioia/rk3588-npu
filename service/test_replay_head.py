# SPDX-License-Identifier: MIT
import math
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'requires NumPy on the replay host')
class Projection(unittest.TestCase):
    def test_packed_rows(self):
        from replay_head import project
        # The bytes represent signed codes offset by 128, K varies fastest.
        packed = np.array([[129, 126, 128, 132], [127, 131, 128, 128]], dtype='u1').view('<i4')
        x = np.array([[1., 2., 0., -3.]])
        scale = np.array([[.25], [.5]])
        f, q = project(x, np.array([1., 0., 0., 0.]), packed, scale)
        rms = math.sqrt(3.5 + 1e-6)
        np.testing.assert_allclose(f, [[-3.5/rms, 2/rms]])
        unit = 3/(127*rms)
        np.testing.assert_allclose(q, [[(-85-508)*unit/4, 85*unit]])


if __name__ == '__main__':
    unittest.main()
