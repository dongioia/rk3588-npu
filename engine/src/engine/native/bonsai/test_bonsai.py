# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_bonsai import gate,graph,split

def data(name):
    return Path(__file__).with_name(name+'.txt').read_text().splitlines()

class Tests(unittest.TestCase):
    def test_graph(self):
        for name,short,n in [('graph9',False,4),('graph27',True,2)]:
            lines=data(name)
            self.assertEqual(len(graph(lines,short)['P']),n)
            for i,j,value in [(0,3,'nan'),(2,1,'0'),(3,2,'S'),(-1,2,'1')]:
                copy=lines.copy()
                fields=copy[i].split()
                fields[j]=value
                copy[i]=' '.join(fields)
                with self.assertRaises(ValueError):graph(copy,short)

    def test_joint(self):
        self.assertEqual(len(graph(data('joint27'),short=True,joint=True)['G']),2)
        lines=data('joint9')
        self.assertEqual(len(graph(lines,joint=True)['G']),4)
        lines[1]='queue 4096 0 64 100'
        with self.assertRaises(ValueError):graph(lines,joint=True)

    def test_gate(self):
        lines=data('gate')
        self.assertEqual(len(gate(lines)['R']),8)
        for i,j,value in [(3,5,'1'),(-1,2,'15359'),(6,4,'inf'),(9,3,'X')]:
            copy=lines.copy()
            fields=copy[i].split()
            fields[j]=value
            copy[i]=' '.join(fields)
            with self.assertRaises(ValueError):gate(copy)

    def test_split(self):
        lines=data('split')
        self.assertEqual(len(split(lines)['M']),24)
        with self.assertRaises(ValueError):split(lines[:-1])
        lines[2]=lines[1]
        with self.assertRaises(ValueError):split(lines)

if __name__=='__main__':
    unittest.main()
