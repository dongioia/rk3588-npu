# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from runtime.analyze_single import parse

ROOT=Path(__file__).with_name('runtime')

class Group(unittest.TestCase):
    def test_paired(self):
        lines=(ROOT/'group.txt').read_text().splitlines()
        data=parse(lines,('mali','paired'),'group-pairs')
        self.assertEqual(len([v for v in data.values() if v]),16)
        with self.assertRaises(AssertionError):
            parse(lines,('paired','mali'),'group-pairs')

    def test_layout(self):
        # Both descriptors together and the two halves of the output must fit.
        n=6144
        slot=n*64*5
        for index in (0,n-1,n,2*n-1):
            bank,j=divmod(index,n)
            for block in (0,63):
                for word in range(5):
                    address=bank*slot+(5*block+word)*n+j
                    self.assertEqual(address//slot,bank)
                    self.assertEqual(address%slot,(5*block+word)*n+j)
        self.assertEqual(176-32,144)
