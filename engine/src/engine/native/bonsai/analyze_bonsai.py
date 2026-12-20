# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import mean,median
import math
import sys

def need(ok):
    if not ok:
        raise ValueError('incomplete or inconsistent benchmark')

def positive(v):
    x=float(v)
    need(0<x<math.inf)
    return x

def graph(lines,short=False,joint=False):
    order=('HP','PH') if short else ('HPPH','PHHP')
    expect=[(str(t),m) for t in range(2) for m in 'S']
    expect.extend((str(t),m) for t in range(2) for m in order[t])
    rows=[l.split() for l in lines]
    need(len(rows)==((7 if short else 15) if joint else len(expect)+2) and rows[-1][0]=='final')
    if joint:
        expect=[(str(t),m) for t,modes in enumerate(('PG','GP') if short else ('PFGGFP','GFPPFG')) for m in modes]
        label,width,count,banks,ms=rows[1]
        need(label=='queue' and int(width)>0 and int(width)%64==0 and int(count)==int(banks)>0 and positive(ms))
        setup=rows[0]
        trials=rows[2:-1]
    else:
        setup=rows[2]
        trials=rows[:2]+rows[3:-1]
    need(len(setup)==5 and setup[0]=='panels' and setup[1:4]==rows[-1][1:])
    need(int(setup[1])>0 and int(setup[2])>0 and positive(setup[3]) and positive(setup[4]))
    values={m:[] for m in (('PG' if short else 'PFG') if joint else 'SHP')}
    for (t,m),fields in zip(expect,trials):
        name,i,mode,a,b,rss=fields
        need((name,i,mode)==('verified',t,m) and int(rss)>0)
        values[m].append((positive(a),positive(b)))
    return values

def gate(lines):
    need(len(lines)==34 and lines[-1]=='ledger 1920 15360')
    for l,name in zip(lines,['cpu_setup','gpu_setup','npu_setup']):
        label,ms,size=l.split()
        need(label==name and int(size)>0 and positive(ms))
    expect=[(str(t),str(r),m) for t in range(2) for r in range(5) for m in ('RVA' if r%2 else 'AVR')]
    data={m:[] for m in 'AVR'}
    for key,line in zip(expect,lines[3:-1]):
        label,t,r,m,ms,bad=line.split()
        need(label=='compare' and key==(t,r,m) and bad=='0')
        value=positive(ms)
        if r!='0':data[m].append(value)
    return data

def split(lines):
    expect=[(str(t),str(r),m) for t in range(2) for r in range(13) for m in ('LMSA' if r%2 else 'ASML')]
    need(len(lines)==len(expect))
    data={m:[] for m in 'ASML'}
    for key,line in zip(expect,lines):
        label,t,r,m,total,submitted,finished=line.split()
        need(label=='split' and key==(t,r,m))
        value=positive(total)
        need(0<=float(submitted)<float(finished)<=value)
        if r!='0':data[m].append(value)
    return data

if __name__=='__main__':
    root=Path(__file__).parent
    for name in sys.argv[1:] or ['graph9','graph27','joint9','joint27','gate','split']:
        lines=(root/(name+'.txt')).read_text().splitlines()
        if name.startswith('graph') or name.startswith('joint'):
            for m,rows in graph(lines,name.endswith('27'),name.startswith('joint')).items():
                a,b=map(mean,zip(*rows))
                print(name,m,len(rows),*[round(x,4) for x in (a,b,16000/b,a+b)])
        else:
            for m,rows in (split if name=='split' else gate)(lines).items():
                n=len(rows)//2
                print(name,m,len(rows),*[round(x,4) for x in (min(rows),median(rows),max(rows),median(rows[:n]),median(rows[n:]))])
