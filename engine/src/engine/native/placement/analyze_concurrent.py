# SPDX-License-Identifier: AGPL-3.0-only
"""Check timing records. The native binary checks output bytes."""
from pathlib import Path
from statistics import median
import math
import sys

MODES = 'ACLPSTEF'
PAIRS = ('LP','ST','EF')

def read(lines):
    order = [(str(i),m) for i in range(31) for m in (MODES[::-1] if i%2 else MODES)]
    submits = sum(0 if m in 'AC' else 9 if m in 'ST' else 3 for _,m in order)
    tasks = sum(54 for _,m in order if m not in 'AC')
    if len(lines)!=len(order)+9 or lines[-1]!=f'ledger {submits} {tasks}':
        raise ValueError('incomplete run or unexpected ledger')
    for i,line in enumerate(lines[:8]):
        fields=line.split()
        if i<6 and i%2==0:
            label,t=fields
            if label!='expand_ms':
                raise ValueError('expansion')
        elif i<6:
            label,t,size=fields
            if label!='pack_cpu' or int(size)!=6054912:
                raise ValueError('CPU weights')
        else:
            label,n,t,size=fields
            if (label,n)!=('setup','9' if i==6 else '3') or int(size)<2*2304**2:
                raise ValueError('Rocket weights')
        if not 0<float(t)<math.inf:
            raise ValueError('setup time')
    values={m:[] for m in MODES}
    for (i,m),line in zip(order,lines[8:-1]):
        label,number,mode,*data=line.split()
        if (label,number,mode)!=('match',i,m):
            raise ValueError('trial order')
        total,prep,a,b,c,d,wait=map(float,data)
        if not (0<prep<=a<b<=total<math.inf and 0<=wait<=total):
            raise ValueError('CPU interval')
        if m in 'AC':
            if (c,d)!=(0,0):
                raise ValueError('unexpected NPU')
        elif not prep<=c<d<=total:
            raise ValueError('Rocket interval')
        if m in 'LSE' and d>a:
            raise ValueError('serial overlap')
        if m in 'PTF':
            if abs(total-b-wait)>1e-5:
                raise ValueError('join')
        elif wait:
            raise ValueError('unexpected join')
        if i!='0':
            values[m].append((total,prep,b-a,d-c,max(0,min(b,d)-max(a,c)),wait))
    return values

def metrics(rows):
    times=sorted(x[0] for x in rows)
    t,*other=map(median,zip(*rows))
    return (t,times[math.ceil(.95*len(times))-1],*other)

def paired(x,y):
    savings=[100*(1-b[0]/a[0]) for a,b in zip(x,y)]
    return median(savings),sum(v>0 for v in savings),median(savings[::2]),median(savings[1::2])

if __name__=='__main__':
    data=read(Path(sys.argv[1]).read_text().splitlines())
    print('mode median p95 prep cpu rocket overlap wait (ms)')
    for m in MODES:
        print(m,*[round(x,4) for x in metrics(data[m])])
    print('from to paired reduction (%) wins odd (%) even (%)')
    for a,b in (*PAIRS,*(a+b for a in 'AC' for b in 'PTF')):
        print(a,b,*[round(x,3) for x in paired(data[a],data[b])])
    print('mode median delay from preparation end to Rocket worker start (ms)')
    records=[l.split() for l in Path(sys.argv[1]).read_text().splitlines() if l.startswith('match ')]
    for m in 'LPSTEF':
        print(m,round(median(float(r[7])-float(r[4]) for r in records if r[1]!='0' and r[2]==m),4))
