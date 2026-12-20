# SPDX-License-Identifier: AGPL-3.0-only
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import tempfile
import unittest

from analyze_ops9 import requests
from analyze_down9 import check

ROOT=Path(__file__).parent

class Profile(unittest.TestCase):
    def test_nodes(self):
        with redirect_stdout(io.StringIO()):
            runs=requests(ROOT/'ops9.txt','T')
        with (ROOT/'nodes9.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),8*1402)
        for (t,r,c),values in runs.items():
            if c!='T' or r==0:
                continue
            group=[x for x in rows if (x['text'],x['round'])==(str(t),str(r))]
            self.assertEqual(len(group),1402)
            self.assertEqual(len({x['node'] for x in group}),1402)
            self.assertEqual(sum(int(x['covered_ns']) for x in group),values[-1])
            self.assertEqual(sum(int(x['covered_ns'])>0 for x in group),62)
            for x in group:
                self.assertEqual(int(x['wall_ns']),int(x['residual_ns'])+int(x['covered_ns']))
            downs=[x for x in group if x['matrix']=='ffn_down.weight']
            self.assertEqual([x['layer'] for x in downs],list(map(str,range(32))))
            self.assertEqual([x['b1'] for x in downs],['64']*31+['1'])

    def test_down(self):
        with redirect_stdout(io.StringIO()):
            check(ROOT/'down9.txt')

    def test_missing_projection(self):
        with tempfile.TemporaryDirectory() as d:
            log=Path(d)/'partial.txt'
            log.write_text((ROOT/'down9.txt').read_text().replace('down 31 ','down 30 ',1))
            with redirect_stdout(io.StringIO()), self.assertRaises(AssertionError):
                check(log)
