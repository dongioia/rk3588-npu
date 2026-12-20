# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import unittest
from analyze_phase import analyze

class TestPhase(unittest.TestCase):
    raw=Path(__file__).with_name('phase.txt').read_text()

    def test_rounds(self):
        times,samples=analyze(self.raw)
        self.assertEqual([len(x) for x in times.values()],[8]*3)
        self.assertEqual(len(samples),8)
        self.assertEqual(times['R'],[float(l.split()[4]) for l in self.raw.splitlines()
                         if l.startswith('compare ') and l.split()[3]=='R' and l.split()[2]!='0'])

    def test_reject(self):
        rows=self.raw.splitlines()
        index=next(i for i,row in enumerate(rows) if row.startswith('phase '))
        for i,col,value in [(0,5,'1'),(1,3,'R'),(2,4,'nan'),(2,4,'0.001'),
                            (index,1,'4'),(index,3,'-1'),(index,11,'0'),
                            (index,22,'65'),(-1,2,'15359')]:
            with self.subTest(i=i,col=col):
                fields=rows[i].split()
                fields[col]=value
                altered=rows.copy()
                altered[i]=' '.join(fields)
                with self.assertRaises(ValueError):
                    analyze('\n'.join(altered))

if __name__=='__main__':
    unittest.main()
