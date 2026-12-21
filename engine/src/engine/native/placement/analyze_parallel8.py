# SPDX-License-Identifier: AGPL-3.0-only
"""Check group order, branch clocks, coverage and submission totals."""
from pathlib import Path
from statistics import median
import math


def read(lines):
    order = ['ASFT', 'STAF', 'TFSA', 'FATS']
    it = iter(lines)
    data = {m: [] for m in 'ASTF'}
    jobs = 0
    for i in range(33):
        for m in order[(i-1) % 4] if i else 'ASTFTRN':
            fields = next(it, '').split()
            if len(fields) != 10 or fields[:3] != ['match', str(i), m]:
                raise ValueError(f'expected round {i} path {m}')
            values = list(map(float, fields[3:]))
            wall, cpu, prep, start, end, launch, ready = values
            if not all(map(math.isfinite, values)) or cpu <= 0 or not 0 < prep <= start < end <= wall:
                raise ValueError('worker interval')
            if m in 'STF':
                jobs += 9
                if not prep <= launch < ready <= wall or (m == 'S' and ready > start):
                    raise ValueError('Rocket interval')
            elif launch or ready:
                raise ValueError('unexpected device work')
            overlap = max(0, min(end, ready)-max(start, launch))
            if i:
                data[m].append((wall, cpu, cpu*100/wall, prep, end-start,
                                ready-launch, overlap, max(0, ready-end),
                                max(0, end-ready) if m in 'TF' else 0))
        if not i and next(it, '') != 'checked CPU recovery':
            raise ValueError('recovery')
    if list(it) != [f'ledger {jobs} {jobs*6}']:
        raise ValueError('ledger')
    return data


def report(data):
    for m, samples in data.items():
        wall, cpu, *_ = zip(*samples)
        print(m, *(f'{median(v):.4f}' for v in zip(*samples)),
              'range, p95, CPU range', *(f'{v:.4f}' for v in
              (min(wall), max(wall), sorted(wall)[30], min(cpu), max(cpu))),
              'overlaps', sum(row[6] > 0 for row in samples))
    for m, ref in ('TA','FA','SA','TS','FS','TF'):
        for index, label in enumerate(('wall', 'cpu')):
            ratios = [a[index]/b[index] for a, b in zip(data[m], data[ref])]
            print(m, ref, label, f'{100*(median(ratios)-1):+.2f}%',
                  sum(r < 1 for r in ratios), 'wins')


if __name__ == '__main__':
    report(read(Path(__file__).with_name('parallel8.txt').read_text().splitlines()))
