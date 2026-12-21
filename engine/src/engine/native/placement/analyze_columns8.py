# SPDX-License-Identifier: AGPL-3.0-only
"""Validate four worker timelines against successful S9 submits."""
from pathlib import Path
from statistics import median
import math
import random
from analyze_tail8 import split, dispatch

ORDER = ('ATCB', 'TBAC', 'BCTA', 'CABT')
WIDTH = {'B': 192, 'C': 288}


def wave(marks, i):
    base = i*20
    workers = [marks[j:j+6] for j in range(base+2, base+20, 6)]
    return (max(w[1] for w in workers), min(w[3] for w in workers),
            max(w[0] for w in workers)-min(w[0] for w in workers),
            marks[base+1]-marks[base])


def columns(m, opened, closed, marks, stamps):
    ready2, wait2, _, _ = wave(marks, 1)
    ready3 = wave(marks, 2)[0]
    if len(stamps) != 17 or stamps[0] != WIDTH[m]:
        raise ValueError('column count')
    workers = [stamps[j:j+4] for j in range(1, 17, 4)]
    for a,b,c,d in workers:
        if not ready2 <= a < b <= c < d or c < ready3:
            raise ValueError('submit order')
    start = min(w[0] for w in workers)
    pause = max(w[1] for w in workers)
    resume = min(w[2] for w in workers)
    if start != opened or max(w[3] for w in workers) != closed:
        raise ValueError('worker span')
    return [pause-start, closed-resume, pause-wait2, pause-marks[40],
            start-ready2, resume-ready3]


def read(lines):
    it = iter(lines)
    data = {m: [] for m in 'ATBC'}
    jobs = 0
    for i in range(33):
        for m in ORDER[(i-1)%4] if i else 'ATBCCRN':
            fields = next(it, '').split()
            live = m in 'TBC'
            size = 89 if m in WIDTH else 72 if live else 12
            if fields[:3] != ['match', str(i), m] or len(fields) != size:
                raise ValueError('coverage')
            v = list(map(float, fields[3:]))
            wall, cpu, prep, start, last, begin, end, opened, closed = v[:9]
            if not all(map(math.isfinite, v)) or cpu <= 0 or not 0 < prep <= start < last <= opened < closed <= wall:
                raise ValueError('group')
            stats = [wall, cpu, 100*cpu/wall, prep, last-start, end-begin]
            if live:
                if not prep <= begin < end <= wall:
                    raise ValueError('S9')
                jobs += 9
                marks = v[9:69]
                split(last, begin, end, marks)  # Check every phase, including noncritical stripes.
                stats += dispatch(last, begin, marks)
                stats += [closed-end, opened-last]
                for w in (1, 2):
                    stats += list(wave(marks, w)[2:])
                if m in WIDTH:
                    stats += columns(m, opened, closed, marks, v[69:])
            elif begin or end:
                raise ValueError('CPU path')
            if i:
                data[m].append(stats)
        if i == 0 and next(it, '') != 'checked CPU recovery':
            raise ValueError('fallback')
    if jobs != 900 or list(it) != [f'ledger {jobs} {jobs*6}']:
        raise ValueError('ledger')
    return data


def intervals(pairs):
    """Resample all eight complete order cycles, keeping matched calls together."""
    if len(pairs) != 32:
        raise ValueError('incomplete cycles')
    rng = random.Random(3588)
    blocks = [pairs[i:i+4] for i in range(0, 32, 4)]
    gains, tails = [], []
    for _ in range(2000):
        sample = [x for block in rng.choices(blocks, k=8) for x in block]
        gains.append(100*(1-median(a[0]/b[0] for a,b in sample)))
        tails.append(sorted(a[0] for a,b in sample)[30]/sorted(b[0] for a,b in sample)[30])
    gains.sort()
    return gains[49], gains[1949], sorted(tails)[1949]


def report(data):
    print('wall CPU load prep initial S9 common skew finish-minus-S9 start-delay '
          'spread2 wave2 spread3 wave3 first second pause-minus-wait2 pause-minus-wave3 lag2 lag3')
    for m, samples in data.items():
        wall, cpu, *_ = zip(*samples)
        print(m, *(f'{median(v):.4f}' for v in zip(*samples)), 'min max p95 cpu range',
              *(f'{x:.4f}' for x in (min(wall), max(wall), sorted(wall)[30], min(cpu), max(cpu))))
        if m != 'A':
            print('finished by S9', sum(x[8] <= 0 for x in samples))
        if m in WIDTH:
            print('paused by first BO return, by wave 3',
                  *(sum(x[i] <= 0 for x in samples) for i in (16, 17)))
    for m, ref in ('TA','BA','CA','BT','CT','CB'):
        pairs = list(zip(data[m], data[ref]))
        for i, label in enumerate(('wall','cpu')):
            ratios = [a[i]/b[i] for a,b in pairs]
            print(m, ref, label, f'{100*(median(ratios)-1):+.2f}%',
                  sum(r < 1 for r in ratios), 'wins',
                  *(f'{100*(median(ratios[k::4])-1):+.2f}%' for k in range(4)))
        print(m, ref, 'gain interval %, upper p95 ratio', *(f'{x:.4f}' for x in intervals(pairs)))
        if ref == 'T':
            print('paired ms wall S9 skew spread2 spread3',
                  *(f'{median(a[i]-b[i] for a,b in pairs):+.4f}' for i in (0,5,7,10,12)))


if __name__ == '__main__':
    report(read(Path(__file__).with_name('columns8.txt').read_text().splitlines()))
