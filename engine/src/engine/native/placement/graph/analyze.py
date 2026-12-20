# SPDX-License-Identifier: AGPL-3.0-only
"""Check dispatch coverage, the two seeds and post-failure behavior."""
from pathlib import Path

def analyze(lines):
    rows=iter(lines)
    total=0
    for name,nv in [('lxask',151936),('qwen',248320),('gemma',262208),
                    ('unsloth',200058),('ista',200058)]:
        assert next(rows)=='enter-'+name
        counts=[]
        for seed in (31,111):
            modes=range(2 if name=='ista' or seed==31 else 4)
            for mode in modes:
                tag,label,*v=next(rows).split()
                assert (tag,label)==('verified',name)
                i,m,n,gpu,cpu=map(int,v)
                assert (i,m,n)==(seed,mode,2*nv)
                if mode in (0,3):
                    assert (gpu,cpu)==(0,0)
                if mode==1:
                    assert gpu%2==cpu%2==0
                    assert (gpu==0 and cpu>0) if name=='ista' else gpu>0
                    counts.append((gpu//2,cpu//2))
                    total+=n
                if mode==2:
                    assert gpu==1
        assert counts[0]==counts[1] and next(rows)=='complete'
        print(name,'GPU pairs, CPU pairs per step',*counts[0])
    assert next(rows,None) is None
    return total

if __name__=='__main__':
    print('normal path logits',analyze(Path(__file__).with_name('records.txt').read_text().splitlines()))
