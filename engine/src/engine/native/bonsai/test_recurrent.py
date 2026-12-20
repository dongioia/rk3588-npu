# SPDX-License-Identifier: AGPL-3.0-only
import unittest
from pathlib import Path
from runtime.analyze_single import parse

class Recurrent(unittest.TestCase):
    def test_order(self):
        lines=(Path(__file__).parent/'runtime/joint.txt').read_text().splitlines()
        data=parse(lines,('paired','joint'),'joint-pairs')
        self.assertEqual(sum(v is not None for v in data.values()),16)
        with self.assertRaises(AssertionError):
            parse(lines[0:2]+lines[3:],('paired','joint'),'joint-pairs')

    def test_qkv_gate_range(self):
        # Both input banks use a separate leading dimension.
        for index in (0,4095,4096,6143):
            j,n,base=(index,4096,0) if index<4096 else (index-4096,2048,5*64*4096)
            self.assertLess(j,n)
            self.assertLess(base+319*n+j,5*64*6144)
            self.assertEqual((base+319*n+j-base)%n,j)
        self.assertEqual(32+32+24+8+24,120)
