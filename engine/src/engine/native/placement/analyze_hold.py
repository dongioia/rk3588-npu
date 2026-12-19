# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import median
import random,sys,math

def analyze(data):
    lines=data.splitlines()
    assert 'exact' in lines
    rows=[r.split() for r in lines if r.startswith('split 1024 ')]
    assert ''.join(x[2] for x in rows)=='DHHDHDDH'*17
    blocks=[]
    for i in range(8,len(rows),4):
        times={k:[float(x[3]) for x in rows[i:i+4] if x[2]==k] for k in 'DH'}
        assert all(math.isfinite(x) and x>0 for values in times.values() for x in values)
        blocks.append((times['D'],times['H'][::-1]))
    def gain(batch):
        return 100*median(1-h/d for ds,hs in batch for h,d in zip(hs,ds))
    rng=random.Random(3588)
    dist=sorted(gain(rng.choices(blocks,k=len(blocks))) for _ in range(2000))
    for k in [0,1]:
        t=sorted(x for b in blocks for x in b[k])
        print('DH'[k],len(t),median(t),t[math.ceil(.95*len(t))-1])
    print('gain',gain(blocks),dist[49],dist[1949])
if __name__=='__main__':analyze(Path(sys.argv[1]).read_text())
