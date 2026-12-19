# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import math,sys,statistics
def analyze(lines):
    assert 'exact' in lines
    rows=[x.split() for x in lines if x.startswith('split 1024 ')]
    assert ''.join(x[2] for x in rows)=='SDHPPHDS'*17
    totals={}
    for mode in 'DHSP':
        t=[list(map(float,x[3:])) for x in rows[8:] if x[2]==mode]
        assert len(t)==32 and all(0<=w+m+l<=a and math.isfinite(a) for a,w,m,l in t)
        totals[mode]=[statistics.median(c) for c in zip(*t)]
        print(mode,*totals[mode])
    saving=totals['D'][0]-totals['H'][0]
    if saving>0:
        print('payback',*(math.ceil(totals[k][-1]/saving) for k in 'SP'))
    return totals
if __name__=='__main__':
    parts=Path(sys.argv[1]).read_text().split('run ')
    assert len(parts)==3
    for part in parts[1:]:
        print(part.splitlines()[0])
        analyze(part.splitlines())
