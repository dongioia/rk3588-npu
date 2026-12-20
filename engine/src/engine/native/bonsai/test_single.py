# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from runtime.analyze_single import parse

class Decode(unittest.TestCase):
    def test_codes(self):
        for byte in range(256):
            v=(byte | (byte<<12)) & 0x000f000f
            v=(v | (v<<6)) & 0x03030303
            packed=(v+0x7f7f7f7f)^0x80808080
            for lane in range(4):
                signed=int.from_bytes(packed.to_bytes(4,'little')[lane:lane+1],signed=True)
                self.assertEqual(signed,((byte>>(2*lane))&3)-1)

    def test_pairs(self):
        rows=Path(__file__).with_name('runtime').joinpath('single.txt').read_text().splitlines()
        data=parse(rows)
        self.assertEqual(len(data),24)
        self.assertEqual(sum(v is not None for v in data.values()),16)
        for old,new in [('verified 0 1 mali','verified 0 1 cpu'),
                        ('enter 5 0 mali','enter 0 0 mali'),
                        ('enter 7 2 cpu 16','enter 7 2 cpu 15'),
                        ('complete','partial')]:
            with self.subTest(old=old):
                bad=[x.replace(old,new) for x in rows]
                self.assertNotEqual(bad,rows)
                with self.assertRaises(AssertionError):
                    parse(bad)
