# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the paired single-row run and report forward ms and CPU ms."""
from pathlib import Path
from statistics import mean

def parse(lines, modes=('cpu','mali'), action='pairs'):
    order=[]
    data={}
    pending=None
    assert lines[0]=='start '+action and lines[-1]=='complete'
    for line in lines[1:-1]:
        event,text,r,mode,steps,*times=line.split()
        key=int(text),int(r),mode
        assert steps=='16'
        if event=='enter':
            assert not times and pending is None and key not in data
            pending=key
            order.append(key)
        else:
            assert event=='verified' and pending==key
            pending=None
            if key[1]:
                p,d,a,b=[int(x)/1e6 for x in times]
                assert min(p,d,a,b)>0
                data[key]=p,d,p+d,a,b,a+b
            else:
                assert not times
                data[key]=None
    assert pending is None
    assert order==[(i,r,m) for j,i in enumerate((0,5,7,9)) for r in range(3)
                   for m in (modes[::-1] if (j+r)%2 else modes)]
    return data

def report(data, modes=('cpu','mali')):
    keys=[(i,r) for i in (0,5,7,9) for r in (1,2)]
    def columns(mode):
        return list(zip(*(data[i,r,mode] for i,r in keys)))
    def show(*items):
        print(*(round(v,5) if isinstance(v,float) else v for v in items))
    print('ms prefill, decode, total, CPU prefill, CPU decode, CPU total')
    for mode in modes:
        cols=columns(mode)
        for f in (mean,min,max):
            show(mode,f.__name__,*map(f,cols))
        show('steps/s and busy cores',16000/mean(cols[1]),mean(cols[4])/mean(cols[1]))
    for n,(cpu,gpu) in enumerate(zip(columns(modes[0]),columns(modes[1]))):
        diff=[x-y for x,y in zip(cpu,gpu)]
        show(n,'saved percent, ms, range',100*mean(diff)/mean(cpu),mean(diff),min(diff),max(diff))
        if n in (1,4):
            show('by text ms',*[mean(diff[k:k+2]) for k in range(0,8,2)])

if __name__=='__main__':
    report(parse(Path(__file__).with_name('single.txt').read_text().splitlines()))
