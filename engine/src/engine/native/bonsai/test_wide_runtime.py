# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import tempfile
import unittest
from runtime.wide import specialize
from runtime.analyze_wide import parse

ROOT=Path(__file__).with_name('runtime')

class WideRuntime(unittest.TestCase):
    def test_specialize(self):
        with tempfile.TemporaryDirectory() as work:
            d=Path(work)/'runtime'
            specialize(ROOT,d)
            self.assertIn('k==6144 && n==5120',(d/'route.inc').read_text())
            self.assertIn('x,6144,',(d/'recurrent.inc').read_text())
            self.assertIn('x,10240,',(d/'recurrent.inc').read_text())
            self.assertIn('tb_gate[6144]',(d/'recurrent.inc').read_text())
            self.assertIn('q+40*ith',(d/'pair.inc').read_text())
            self.assertIn('params.wsize>=160',(d/'prepare.py').read_text())
            self.assertIn('n==12288',(d/'route.inc').read_text())
            self.assertIn('7673194848LL',(d/'worker.cpp').read_text())
            with self.assertRaises(FileExistsError):
                specialize(ROOT,d)

    def test_wide_order(self):
        lines=(ROOT/'wide_pairs.txt').read_text().splitlines()
        self.assertEqual(len(parse(lines)['joint']),2)
        with self.assertRaises(AssertionError):
            parse(lines[:-2]+lines[-1:])
