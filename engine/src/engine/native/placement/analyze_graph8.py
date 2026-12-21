# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the recorded schedules and summarize warm forward calls."""
from pathlib import Path
from statistics import mean, median
from math import isfinite

TEXTS = ('Chart', 'Garden')


def read(lines):
    it = iter(lines)
    data = {}
    irqs = 0
    for i, order in enumerate(('VACCA', 'VCAAC')):
        groups, samples = [], []
        for m in order:
            if next(it, '') != f'enter {i} {m}':
                raise ValueError('schedule')
            if m == 'V':
                for _ in range(3):
                    tag, *parts = next(it, '').split()
                    if tag != 'group' or len(parts) != 9:
                        raise ValueError('missing group')
                    layer, *jobs = map(int, parts)
                    ids = jobs[::2]
                    if not 6 <= layer <= 17 or len(set(ids)) != 4 or any(e not in range(128) for e in ids):
                        raise ValueError('expert')
                    for n, low, high in zip(jobs[1::2], (80,32,32,32), (109,50,48,47)):
                        if not low <= n <= high:
                            raise ValueError('shape')
                    groups.append((layer, *jobs))
                if len({g[0] for g in groups}) != 3:
                    raise ValueError('duplicate layer')
            f = next(it, '').split()
            if len(f) != 14 or f[:3] != ['exact', str(i), m]:
                raise ValueError('result')
            pre, gen, pc, gc = map(float, f[3:7])
            visits, calls, rows = map(int, f[7:10])
            setup, provider = map(float, f[10:12])
            rejected, jobs = map(int, f[12:])
            if not all(isfinite(x) and x > 0 for x in (pre, gen, pc, gc)):
                raise ValueError('measurement')
            if not (0 <= setup < pre and 0 <= provider < pre) or (setup > 0) != (m == 'V'):
                raise ValueError('setup')
            expected = sum(sum(g[2::2]) for g in groups) if m != 'A' else 0
            if (visits, calls, rows, rejected, jobs) != (29, 0 if m == 'A' else 3, expected,
                                                        int(m == 'V'), 0 if m == 'A' else 27):
                raise ValueError('routing or recovery')
            if (provider > 0) != (m != 'A'):
                raise ValueError('provider')
            irqs += jobs
            if m == 'V':
                data[i] = (groups, setup, samples)
                continue
            samples.append((m, (pre, gen, pre+gen, pc, gc, pc+gc, 100*pc/pre, 100*gc/gen,
                                100*(pc+gc)/(pre+gen), 128000/pre, 8000/gen, provider)))
    if irqs != 162 or list(it) != [f'ledger {irqs} {irqs*6}']:
        raise ValueError('ledger')
    return data


def pairs(samples):
    for k in (0, 2):
        paths = dict(samples[k:k+2])
        yield [100*(c/a-1) for a,c in zip(paths['A'][:6], paths['C'][:6])]


def report(data):
    print('ms pre gen total cpu-pre cpu-gen cpu-total, % load pre gen total, t/s pre gen, provider ms')
    combined = []
    for i, (groups, setup, samples) in data.items():
        print(TEXTS[i], 'layers', [g[0] for g in groups], 'setup ms', setup)
        for m in 'AC':
            cols = list(zip(*(x for mode,x in samples if mode == m)))
            print(m, *(f'{mean(v):.4f}' for v in cols))
            print('ranges', *(f'{min(v):.2f}–{max(v):.2f}' for v in cols[:6]))
        for delta in pairs(samples):
            combined.append(delta)
            print('paired %', *(f'{v:+.4f}' for v in delta))
    print('median paired %', *(f'{median(v):+.4f}' for v in zip(*combined)))
    print('wins', *(sum(x<0 for x in v) for v in zip(*combined)))


if __name__ == '__main__':
    report(read(Path(__file__).with_name('graph8.txt').read_text().splitlines()))
