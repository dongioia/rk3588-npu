# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import tempfile
import unittest

from analyze_ssm9 import parse

LOG = Path(__file__).with_name('ssm9.txt')

class SquareSplit(unittest.TestCase):
    def test_graph(self):
        runs, spans = parse(LOG)
        self.assertEqual(len(runs),48)
        self.assertEqual({k for k in spans if k[1] in ('gate','ssm')},
                         {('G','gate'),('S','ssm'),('B','gate'),('B','ssm')})
        self.assertTrue(all(len(v)==8 for v in spans.values()))
        for mode in 'QGSB':
            for r in (1,2):
                positions = [i%4 for i,(_,n,c) in enumerate(runs) if c==mode and n==r]
                self.assertEqual(sorted(positions),[0,1,2,3])

    def test_reject(self):
        text = LOG.read_text()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'records.txt'
            for old,new in [('gate 24 ','gate 23 '),('ssm 24 ','ssm 0 '),
                            ('ssm 0 ','ssm 24 '),('enter 0 0 Q','enter 0 0 S'),
                            ('qkv 32 ','qkv 31 '),('copies 0','copies 1'),
                            ('gatebank 2048','gatebank 4096'),('complete','partial')]:
                with self.subTest(old=old):
                    self.assertIn(old,text)
                    p.write_text(text.replace(old,new,1))
                    with self.assertRaises(AssertionError):
                        parse(p)
