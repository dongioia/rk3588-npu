# SPDX-License-Identifier: AGPL-3.0-only
"""Summarize non-overlapping caller intervals and derive logical storage costs."""
from pathlib import Path
from statistics import mean

# role, calls/step, GPU columns, weights per column
SHAPES = [('ffn',64,6144,4096),('down',32,2048,12288),
          ('qkv/q',32,4096,4096),('attention gate',24,2048,4096),
          ('ssm out',24,2048,4096)]
MIB=1024**2

def costs():
    for role,calls,cols,k in SHAPES:
        blocks=calls*cols*k//64
        yield role,blocks*20/MIB,blocks*18/MIB,blocks*8*4/MIB,calls*cols*4/MIB

def intervals(lines):
    order=['paired','mali','paired','paired','mali','mali','paired','paired','mali']
    rows=iter(lines)
    data={'mali':[], 'paired':[]}
    for i,mode in enumerate(order):
        groups=range(5) if mode=='mali' else range(1,6)
        sample={}
        for group in groups:
            g,n,a,b,c,same=map(int,next(rows).split())
            count=32 if g==5 else SHAPES[g][1]
            assert g==group and n==16*count and min(a,b,c)>0
            assert 0<=same<=(n if g==3 else 0)
            sample[g]=(a/16e6,b/16e6,c/16e6,same)
        if i:
            data[mode].append(sample)
    assert next(rows,None) is None
    return data

if __name__=='__main__':
    data=intervals(Path(__file__).with_name('intervals.txt').read_text().splitlines())
    print('MiB per step: GPU weights, CPU suffix weights, hypothetical Rocket partials, GPU outputs')
    for row in costs():
        print(*row)
    print('total',*[sum(row[i] for row in costs()) for i in range(1,5)])
    for mode,samples in data.items():
        print(mode,'ms per token: launch, caller suffix, finish including copy, sum')
        for role in (*samples[0].keys(),'total'):
            values=[sum((s[role][j] if role!='total' else sum(v[j] for v in s.values()))
                        for s in samples)/len(samples) for j in range(3)]
            print(role,*[round(x,4) for x in values+[sum(values)]])
        print('same input',sum(s[3][3] for s in samples),'of',24*16*len(samples))
