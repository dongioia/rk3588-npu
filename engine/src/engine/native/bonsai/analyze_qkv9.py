# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the D/Q comparison and report elapsed and process CPU ms."""
from pathlib import Path
from statistics import mean
from analyze_ops9 import requests

def check(path):
    runs = requests(path, 'Q', 'D')
    order = []
    spans = []
    pending = []
    banks = {}
    for line in Path(path).read_text().splitlines():
        x = line.split()
        tag = x[0]
        if tag == 'enter':
            assert not pending
            t, r, c = int(x[1]), int(x[2]), x[3]
            order.append((t, r, c))
            pending = ['qkv', 'down', 'profile', 'copies', 'verified']
        elif tag in ('qkv', 'down', 'profile', 'copies', 'verified'):
            assert pending and pending.pop(0) == tag
            if tag in ('qkv', 'down'):
                count, *times = map(int, x[1:])
                assert len(times) == 6
                if tag == 'qkv' and c == 'D':
                    assert count == 0 and not any(times)
                    continue
                assert count == (31 if tag == 'down' else 32)
                assert min(times) > 0 and sum(times[:-1]) <= times[-1]
                if tag == 'qkv' and r:
                    spans.append([v/1e6 for v in times])
            if tag == 'copies':
                assert x == ['copies', '0']
        elif tag in ('banks', 'downbank', 'qkvbank'):
            assert tag not in banks
            banks[tag] = tuple(map(int, x[1:3]))
    assert banks == {'banks': (6144, 62), 'downbank': (2048, 31), 'qkvbank': (4096, 32)}
    assert not pending and len(spans) == 8
    assert order == [(t,r,c) for t in (0,5,7,9) for r in range(3)
                     for c in ('QD' if (t//3+r)%2 else 'DQ')]
    print('QKV ms', *[round(mean(col),3) for col in zip(*spans)])
    for text in (0,5,7,9,None):
        keys = [(t,r) for t,r,c in order if c == 'D' and r and (text is None or t == text)]
        def avg(c,j):
            return mean(runs[t,r,c][j] for t,r in keys)
        print(text, 'saved ms', *[round(avg('D',j)-avg('Q',j),3) for j in range(6)])
        if text is None:
            print('saved %', *[round(100*(1-avg('Q',j)/avg('D',j)),3) for j in range(6)])
            for c in 'DQ':
                print(c, 'busy cores', avg(c,3)/avg(c,0), avg(c,5)/avg(c,2))

if __name__ == '__main__':
    check(Path(__file__).with_name('qkv9.txt'))
