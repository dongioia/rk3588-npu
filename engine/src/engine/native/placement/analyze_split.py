# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import median
import math,sys
def analyze(lines):
    assert 'exact' in lines
    for cols in ['1408','1024','1664']:
        a=[l.split() for l in lines if l.startswith('split '+cols+' ')]
        assert ''.join(l[2] for l in a)=='DHDHHDDHHDHDDHHDDH'
        assert len(a)==18
        rows=[(l[2],*map(float,l[3:])) for l in a[2:]]
        assert all(0<=w+m<=t and math.isfinite(t) for _,t,w,m in rows)
        base=median(r[1] for r in rows if r[0]=='D')
        hybrid,wait,merge=[median(r[i] for r in rows if r[0]=='H') for i in [1,2,3]]
        print(cols,base,hybrid,round(100*(hybrid/base-1),3),wait,merge)
if __name__=='__main__':analyze(Path(sys.argv[1]).read_text().splitlines())
