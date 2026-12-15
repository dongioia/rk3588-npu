# SPDX-License-Identifier: MIT
import io
import math
import struct
import unittest

from localize_kl import localize


def stream(*items):
    return io.BytesIO(struct.pack(f'<{len(items)}f', *items))


class Attribution(unittest.TestCase):
    def test_matched_and_changed(self):
        r = localize(stream(0, 0, 0, 0), stream(0, math.log(3), math.log(3), 0), 2, [1, 0])
        self.assertAlmostEqual(r['mean_kl'], math.log(4/3)/2)
        self.assertAlmostEqual(r['changed_fraction'], .5)
        self.assertEqual(r['disagreements'][0]['position'], 1)
        self.assertAlmostEqual(r['disagreements'][0]['q_ref_choice'], .25)

    def test_identical(self):
        r = localize(stream(2, 1), stream(2, 1), 2, [0])
        self.assertEqual(r['mean_kl'], 0)
        self.assertIsNone(r['changed_fraction'])

    def test_invalid_trace(self):
        with self.assertRaises(ValueError):
            localize(stream(2, 1), stream(1, 2), 2, [0])
        with self.assertRaises(ValueError):
            localize(stream(2, 1), stream(1, 2, 3), 2, [1])
