# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the timing probe transcript before reporting paired results."""
from pathlib import Path
from statistics import median
import math


def read(lines):
    order = ['ASDC', 'SCAD', 'CDSA', 'DACS']
    it = iter(lines)
    data = {m: [] for m in 'ASCD'}
    for i in range(33):
        for m in order[(i-1) % 4] if i else 'ASCDDD':
            fields = next(it, '').split()
            if len(fields) != 5 or fields[:3] != ['match', str(i), m]:
                raise ValueError(f'expected round {i} path {m}')
            wall, cpu = map(float, fields[3:])
            if not all(math.isfinite(x) and x > 0 for x in (wall, cpu)):
                raise ValueError('invalid clock')
            if i:
                data[m].append((wall, cpu))
        if not i and next(it, '') != 'checked CPU recovery':
            raise ValueError('missing recovery')
    if list(it) != ['ledger 711 9234']:
        raise ValueError('wrong device ledger')
    return data


def report(data):
    for m, samples in data.items():
        wall, cpu = zip(*samples)
        load = [100*c/t for t, c in samples]
        print(m, *(f'{x:.4f}' for x in (median(wall), min(wall), max(wall),
              sorted(wall)[30], median(cpu), min(cpu), max(cpu), median(load))))
    for m, ref in ('DS', 'DC', 'DA', 'SC', 'SA', 'CA'):
        for index, label in enumerate(('wall', 'cpu')):
            ratios = [a[index]/b[index] for a, b in zip(data[m], data[ref])]
            print(m, ref, label, f'{100*(median(ratios)-1):+.2f}%',
                  sum(r < 1 for r in ratios), 'wins')


if __name__ == '__main__':
    report(read(Path(__file__).with_name('time8.txt').read_text().splitlines()))
