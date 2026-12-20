# SPDX-License-Identifier: AGPL-3.0-only
"""Run with the verified ops9 log and its private ops.raw file."""
from collections import defaultdict
import csv
from pathlib import Path
import re
from statistics import mean
import sys

def requests(path, variant, control='R'):
    lines=Path(path).read_text().splitlines()
    assert lines[-1]=='complete'
    cases={}
    for line in lines:
        x=line.split()
        if not x:
            continue
        if x[0]=='enter':
            key=(int(x[1]),int(x[2]),x[3])
            assert key not in cases
            covered=None
        if x[0]=='profile':
            assert x[1:3]==['0','0']
            covered=int(x[-1])
        if x[0]=='verified':
            assert key==(int(x[1]),int(x[6]),x[2]) and covered and key not in cases
            pre,dec=map(float,x[3:5])
            cpu,gen=[int(t)/1e6 for t in x[7:]]
            cases[key]=(pre,dec,pre+dec,cpu,gen,cpu+gen,covered)
    assert set(cases)=={(t,r,m) for t in (0,5,7,9) for r in range(3) for m in control+variant}
    for m in control+variant:
        print(m,'ms mean/min/max, prefill, decode, total, CPU by phase and total')
        for col in list(zip(*(v for (_,r,c),v in cases.items() if r and c==m)))[:6]:
            print(*(round(f,3) for f in (mean(col),min(col),max(col))))
    for j in (0,2,3,5):
        d=[v[j]-cases[t,r,control][j] for (t,r,c),v in cases.items() if r and c==variant]
        print('delta',j,mean(d),min(d),max(d))
    return cases

def report(log, raw, output):
    cases=requests(log,'T')
    runs=defaultdict(list)
    for line in Path(raw).read_text().splitlines():
        t,r,*row=line.split('\t')
        runs[int(t),int(r)].append(row)
    assert set(runs)=={(t,r) for t,r,m in cases}
    schema=[row[:-3] for row in runs[0,0]]
    assert len(schema)==1402
    rows=[]
    for (t,r),nodes in runs.items():
        assert [x[:-3] for x in nodes]==schema
        layer=-1
        covered=total=0
        for node,fused,op,name,a,b,dtype,k,n,m,wall,span,cpu in nodes:
            if op=='RMS_NORM' and (a=='model.input_embed' or re.fullmatch(r'l_out-\d+',a)):
                assert a==('model.input_embed' if layer<0 else f'l_out-{layer}')
                layer+=1
            if a.startswith('blk.'):
                assert int(a.split('.')[1])==layer
            label='input' if layer<0 else 'output' if layer==32 else layer
            role=re.sub(r'^blk\.\d+\.', '',a) if op=='MUL_MAT' else '-'
            wall,span,cpu=map(int,(wall,span,cpu))
            assert 0<=span<=wall and cpu>=0
            assert bool(span)==(role in ('ffn_gate.weight','ffn_up.weight') and m=='64')
            covered+=span
            total+=wall
            if r:
                rows.append([t,r,label,node,op,fused,role,dtype,k,n,m,wall,span,wall-span,cpu])
        assert layer==32 and covered==cases[t,r,'T'][-1]
        assert 0<total<cases[t,r,'T'][0]*1e6
    with open(output,'w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('text round layer node op fused_extra matrix type0 a0 a1 b1 wall_ns covered_ns residual_ns worker_cpu_ns'.split())
        writer.writerows(rows)

if __name__=='__main__':
    report(*sys.argv[1:])
