# SPDX-License-Identifier: AGPL-3.0-only
"""Check the full sequence before reporting steady-state request means."""
from pathlib import Path
import statistics as st
import sys

# Vocabulary, GPU and host visits per step, unique packed bytes, bytes per staged step.
shapes = {
    "lxask": (151936, 28, 0, 28*17920*252*4, 28*17920*252*4),
    "qwen": (248320, 56, 0, (32*18432+24*12288)*720*4, (32*18432+24*12288)*720*4),
    "gemma": (262208, 34, 0, 34*20480*720*4, 34*20480*720*4),
    "unsloth": (200058, 30, 6, 12*6144*648*4, 30*6144*648*4),
    "ista-mixed": (200058, 48, 0, 24*6144*720*4, 48*6144*720*4),
    "ista": (200058, 0, 48, 0, 0),
}

def check(name, lines):
    nv, gpu, host, unique, staged = shapes[name]
    modes = 'CSR' if gpu else 'CR'
    plan = []
    for r in range(4):
        for i in (0, 1):
            k = max(0, r-1) % len(modes)
            order = modes[k:] + modes[:k]
            if r and i:
                order = order[::-1]
            plan.extend((i, m, r) for m in order)
    if gpu:
        plan.extend([(0, 'F', 0), (0, 'T', 0)])
    assert len(lines) == 2*len(plan)+1 and lines[-1] == 'complete'
    samples = {m: [] for m in modes}
    lengths = {}
    for pos, (i, m, r) in enumerate(plan):
        key = f'{i} {m} {r}'
        assert lines[pos*2] == 'enter '+key
        row = lines[pos*2+1].split()
        assert row[:4] == ('verified '+key).split() and len(row) == 17
        n, steps, vocab, jobs, arm, upload, copy, *times = map(int, row[4:])
        assert vocab == nv and n > 1 and 0 < steps <= (159 if name=='lxask' else 16)
        assert lengths.setdefault(i,(n,steps)) == (n,steps)
        assert jobs == (gpu*steps if m in 'RS' else int(m=='F'))
        if m == 'F':
            assert 0 <= arm <= host
        else:
            assert arm == (host*steps if m in 'RS' else 0)
        assert upload == (unique if pos == len(modes)-1 else 0), (name,upload,unique)
        assert copy == (steps*staged if m=='S' else 0)
        assert min(times)>0 and all(times[t]+times[t+1]<=times[t+2] for t in (0,3))
        if r:
            samples[m].append([v/1e6 for v in times])
    print(name, lengths, unique, 'bytes, compared logits per timed variant',
          3*sum(s+1 for _,s in lengths.values())*nv)
    for m,rows in samples.items():
        assert len(rows)==6
        cols = list(zip(*rows))
        print(m, ' '.join(f'{st.mean(c):.2f}' for c in cols),
              'range', *(f'{v:.2f}' for t in (2,5) for v in (min(cols[t]),max(cols[t]))),
              'decode/s',round(3000*sum(s for _,s in lengths.values())/sum(cols[1]),3))
        for i in (0,1):
            print(i,' '.join(f'{st.mean(c[i::2]):.2f}±{st.stdev(c[i::2]):.2f}' for c in cols))

if __name__ == '__main__':
    if not __debug__:
        sys.exit('Run with assertions enabled')
    for p in sorted(Path(__file__).parent.glob('requests_*.txt')):
        check(p.stem[9:],p.read_text().splitlines())
