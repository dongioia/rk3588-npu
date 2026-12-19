# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the run order, account for device work and summarize resident calls."""
from pathlib import Path
from statistics import median
import math,sys

def report(lines):
    assert len(lines)==20
    it=iter(lines)
    for n,name in enumerate(('porto','queue','chart','garden')):
        p=n%2
        steps=4 if n<2 else 8
        modes={'C':[],'H':[]}
        for mode in ('WHCCH' if p else 'WCHHC'):
            label,idx,m,pre,decode,gate,*raw=next(it).split()
            assert (label,int(idx),m)==('exact',p,mode)
            a,b,c=map(float,(pre,decode,gate))
            assert all(math.isfinite(x) and x>0 for x in (a,b,c)) and c<=a+.01
            visits,loads,hits,rows,blocked=map(int,raw)
            assert all(int(x)>=0 for x in raw)
            assert visits==loads+hits+blocked and 32*hits<=rows<=64*hits
            if mode=='C':assert visits==0
            else:assert hits>0
            if mode!='W':modes[mode].append((a,b/steps,c,hits,rows,loads,blocked))
        for mode,measurements in modes.items():
            cols=list(zip(*measurements))
            print(name,mode,*[round(median(col),3) for col in cols[:3]],*[sum(col) for col in cols[3:]])
        print('prefill %',round(100*(median(r[0] for r in modes['H'])/median(r[0] for r in modes['C'])-1),3))


def control(lines):
    assert len(lines)==6
    for i,name in enumerate(('chart','garden')):
        warm=[]
        for r in range(3):
            label,key,n,a,b=lines[i*3+r].split()
            assert (label,key,int(n))==('llama',name,r)
            assert all(math.isfinite(float(x)) and float(x)>0 for x in (a,b))
            if r:warm.append((float(a),float(b)/8))
        print(name,'llama',*[round(median(col),3) for col in zip(*warm)])

if __name__=='__main__':
    report(Path(sys.argv[1]).read_text().splitlines())
    control(Path(sys.argv[2]).read_text().splitlines())
