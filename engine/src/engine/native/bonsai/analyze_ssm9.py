# SPDX-License-Identifier: AGPL-3.0-only
"""Check all four graph paths and report paired savings in milliseconds."""
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

ORDERS = {0:'QGBS', 5:'GSQB', 7:'SBGQ', 9:'BQSG'}
BANKS = {'banks':(6144,62), 'downbank':(2048,31), 'qkvbank':(4096,32),
         'gatebank':(2048,24), 'ssmbank':(2048,24)}

def parse(path):
    rows = Path(path).read_text().splitlines()
    assert rows[-1] == 'complete'
    expected = [(t,r,c) for t,order in ORDERS.items() for r in range(3)
                for c in (order[::-1] if r == 2 else order)]
    banks, runs, pending = {}, {}, []
    spans = defaultdict(list)
    for line in rows:
        tag, *x = line.split()
        if tag == 'enter':
            assert not pending
            key = t,r,c = int(x[0]),int(x[1]),x[2]
            assert key == expected[len(runs)]
            pending = ['gate','ssm','qkv','down','profile','copies','verified']
            counts = dict(gate=24 if c in 'GB' else 0, ssm=24 if c in 'SB' else 0,
                          qkv=32, down=31)
        elif tag in BANKS:
            assert tag not in banks
            banks[tag] = tuple(map(int,x[:2]))
        elif tag in ('gate','ssm','qkv','down','profile','copies','verified'):
            assert pending and tag == pending.pop(0)
            if tag in counts:
                calls, *ns = map(int,x)
                assert calls == counts[tag] and len(ns) == 6
                if not calls:
                    assert not any(ns)
                else:
                    assert min(ns)>0 and sum(ns[:-1])<=ns[-1]
                    if r:
                        spans[c,tag].append([n/1e6 for n in ns])
            elif tag == 'profile':
                assert x[:2] == ['0','0'] and int(x[-1])>0
            elif tag == 'copies':
                assert x == ['0']
            else:
                assert key == (int(x[0]),int(x[5]),x[1]) and key not in runs
                p,d = map(float,x[2:4])
                a,b = [int(n)/1e6 for n in x[6:]]
                assert all(isfinite(n) and n>0 for n in (p,d,a,b))
                runs[key] = (p,d,p+d,a,b,a+b)
    assert not pending and list(runs) == expected and banks == BANKS
    return runs, spans

def show(*args):
    print(*(round(n,4) if isinstance(n,float) else n for n in args))

def report(path):
    runs, spans = parse(path)
    keys = [(t,r) for t in ORDERS for r in (1,2)]
    def cols(c):
        return list(zip(*(runs[t,r,c] for t,r in keys)))
    print('ms: prefill, decode, total, CPU prefill, CPU decode, CPU total')
    for c in 'QGSB':
        data = cols(c)
        avg = list(map(mean,data))
        show(c,'mean',*avg)
        show(c,'min',*map(min,data))
        show(c,'max',*map(max,data))
        show(c,'busy cores',avg[3]/avg[0],avg[5]/avg[2])
        for op in ('gate','ssm'):
            if (c,op) in spans:
                show(c,op,*map(mean,zip(*spans[c,op])))
    for base,c in ('QG','QS','QB','GB','SB'):
        diff = [[a-b for a,b in zip(u,v)] for u,v in zip(cols(base),cols(c))]
        show(base,c,'saved %',*[100*mean(d)/mean(u) for d,u in zip(diff,cols(base))])
        show(base,c,'saved ms',*map(mean,diff))
        for j in (0,2,3,5):
            show(j,'range',min(diff[j]),max(diff[j]))
        if base=='Q':
            show(c,'prefill savings by text',*[mean(diff[0][i:i+2]) for i in range(0,8,2)])

if __name__ == '__main__':
    report(Path(__file__).with_name('ssm9.txt'))
