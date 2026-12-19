# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import math,statistics,sys

def read(lines):
    assert lines[-1]=='ledger 5832 5832'
    data=[s.split() for s in lines if s.startswith('match ')]
    expected=[(str(i),m) for i in range(9) for m in ('PSDBNVAC' if i%2 else 'CAVNBDSP')]
    assert [(r[1],r[2]) for r in data]==expected
    for _,_,m,t,w in data:
        assert math.isfinite(float(t)) and 0<=float(w)<float(t)
        if m not in 'DP':assert float(w)==0
    out={}
    for m in 'CAVNBDSP':
        t=[float(r[3]) for r in data[8:] if r[2]==m]
        out[m]=(min(t),statistics.median(t),max(t))
        print(m,*[round(x,4) for x in out[m]])
    return out
if __name__=='__main__':read(Path(sys.argv[1]).read_text().splitlines())

def pair(lines):
    rows=[s.split() for s in lines]
    expected=[(str(i),m) for i in range(33) for m in ('DS' if i%2 else 'SD')]
    assert [(r[1],r[2]) for r in rows]==expected
    for label,_,m,t,l,c,j in rows:
        assert label=='pair' and all(math.isfinite(float(x)) and float(x)>=0 for x in [t,l,c,j])
        assert float(t)+.001>=sum(map(float,[l,c,j]))
    for m in 'SD':
        times=[[float(x) for x in r[3:]] for r in rows[2:] if r[2]==m]
        print(m,*[round(statistics.median(col),5) for col in zip(*times)])
if __name__=='__main__' and len(sys.argv)>2:pair(Path(sys.argv[2]).read_text().splitlines())
