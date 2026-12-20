# SPDX-License-Identifier: AGPL-3.0-only
"""Check split coverage, ordering and per-text savings on the full graph."""
from analyze_ops9 import requests
from pathlib import Path
from statistics import mean

def check(path):
    runs=requests(path,'D')
    spans=[]
    order=[]
    pending=None
    for line in Path(path).read_text().splitlines():
        x=line.split()
        if x[0]=='enter':
            assert pending is None
            t,r,c=int(x[1]),int(x[2]),x[3]
            order.append((t,r,c))
            pending='enter'
        elif x[0]=='down':
            assert pending=='enter'
            pending='down'
            count,*times=map(int,x[1:])
            assert len(times)==6
            if c=='D':
                assert count==31 and min(times)>0 and sum(times[:-1])<=times[-1]
                if r:
                    spans.append([v/1e6 for v in times])
            else:
                assert count==0 and not any(times)
        elif x[0]=='copies':
            assert x==['copies','0']
        elif x[0]=='verified':
            assert pending=='down'
            pending=None
        elif x[0]=='downbank':
            assert x[1:3]==['2048','31']
            bank=float(x[3])
    assert pending is None and bank>0 and len(spans)==8
    assert order==[(t,r,c) for t in (0,5,7,9) for r in range(3)
                   for c in ('DR' if (t//3+r)%2 else 'RD')]
    print('down ms',*[round(mean(col),3) for col in zip(*spans)])
    for text in (0,5,7,9,None):
        keys=[(t,r) for t,r,c in runs if c=='R' and r and (text is None or t==text)]
        def avg(c,j):
            return mean(runs[t,r,c][j] for t,r in keys)
        print(text,'saved ms',*[round(avg('R',j)-avg('D',j),3) for j in range(6)])
        if text is None:
            print('saved %',*[round(100*(1-avg('D',j)/avg('R',j)),3) for j in range(6)])
            for c in 'RD':
                print(c,'busy cores',avg(c,3)/avg(c,0),avg(c,5)/avg(c,2))

if __name__=='__main__':
    check(Path(__file__).with_name('down9.txt'))
