# SPDX-License-Identifier: MIT
import io
from pathlib import Path
import struct
import tempfile
import unittest

import compare_hidden as hidden


class HiddenTest(unittest.TestCase):
    def test_coordinate_change(self):
        # Moving every nonzero coordinate by one preserves pair cosines.
        with tempfile.TemporaryDirectory() as d:
            ref, trace = Path(d)/'states', Path(d)/'hidden'
            with ref.open('wb') as a, trace.open('wb') as b:
                a.truncate(33*129*hidden.WIDTH*4)
                for pos in hidden.POSITIONS:
                    for layer in range(33):
                        a.seek((layer*129+pos-1)*hidden.WIDTH*4)
                        a.write(struct.pack('<ff', pos, layer+1))
                        b.write(struct.pack('<II', 511+pos, layer))
                        b.write(struct.pack('<fff', 0, pos, layer+1))
                        b.write(bytes(4*(hidden.WIDTH-3)))
            scores = hidden.compare(ref, trace)
            self.assertEqual(len(scores), 32)
            self.assertEqual(max(r['maximum'] for r in scores), 0)

    def test_wrong_position(self):
        with self.assertRaises(ValueError):
            hidden.load_trace(io.BytesIO(struct.pack('<II', 536, 0)))

    def test_invalid_values(self):
        for x in (0, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                hidden.vector(io.BytesIO(struct.pack('<f', x)*hidden.WIDTH))
