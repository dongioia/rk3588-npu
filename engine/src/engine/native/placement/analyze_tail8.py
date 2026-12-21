# SPDX-License-Identifier: AGPL-3.0-only
"""Attribute the exposed wall interval once, across three synchronous waves."""
import math
from pathlib import Path
from statistics import median, mean

ORDER = ('ASFT', 'STAF', 'TFSA', 'FATS')


def split(last, begin, end, marks):
    if len(marks) != 60:
        raise ValueError('missing wave')
    previous = begin
    totals = [0.] * 5
    waves = []
    for i in range(0, 60, 20):
        lo, hi = marks[i:i+2]
        workers = [marks[j:j+6] for j in range(i+2, i+20, 6)]
        if not previous <= lo < hi <= end:
            raise ValueError('wave order')
        for w in workers:
            if not lo <= w[0] or w != sorted(w) or w[-1] > hi:
                raise ValueError('worker order')
        # The last reduction in each wave bounds progress to the next.
        # Charge that stripe only. Other stripes can overlap any phase.
        w = max(workers, key=lambda x: x[-1])
        spans = [(w[k], w[k+1]) for k in (0, 2, 4)]
        spans += [(previous, w[0]), (w[-1], hi)]
        for k, (start, stop) in enumerate(spans):
            totals[k] += max(0., stop - max(last, start))
        waves.append(max(0., hi-max(last, previous)))
        previous = hi
    totals[-1] += max(0., end-max(last, previous))
    tail = max(0., end-last)
    gap = tail-sum(totals)
    if gap < -1e-7:
        raise ValueError('double count')
    return totals + [max(0., gap)] + waves


def coverage(last, marks):
    """Union across stripes for each operation. Categories can overlap."""
    result = []
    for k in (0, 2, 4):
        spans = [marks[i+j+k:i+j+k+2] for i in range(0, 60, 20) for j in (2, 8, 14)]
        cursor = last
        elapsed = 0.
        for start, end in sorted(spans):
            elapsed += max(0., end-max(start, cursor))
            cursor = max(cursor, end)
        result.append(elapsed)
    return result


def dispatch(last, begin, marks):
    # Split the pre-submit interval on the stripe that finishes last.
    prior = begin
    common = skew = 0.
    for i in range(0, 60, 20):
        workers = [marks[j:j+6] for j in range(i+2, i+20, 6)]
        first = min(w[0] for w in workers)
        chosen = max(workers, key=lambda x: x[-1])[0]
        common += max(0., first-max(last, prior))
        skew += max(0., chosen-max(last, first))
        prior = marks[i+1]
    return [common, skew]


def read(lines):
    it = iter(lines)
    data = {m: [] for m in 'AFST'}
    jobs = 0
    for i in range(33):
        for m in ORDER[(i-1)%4] if i else 'ASTFTRN':
            fields = next(it, '').split()
            live = m in 'FST'
            if fields[:3] != ['match', str(i), m] or len(fields) != (72 if live else 12):
                raise ValueError('coverage')
            v = list(map(float, fields[3:]))
            wall, cpu, prep, start, last, begin, end, opened, closed = v[:9]
            if not all(map(math.isfinite, v)) or cpu <= 0 or not 0 < prep <= start < last <= wall:
                raise ValueError('group')
            if m == 'F':
                if opened or closed:
                    raise ValueError('extra work')
            elif not last <= opened < closed <= wall or (m == 'S' and opened < end):
                raise ValueError('fourth expert')
            if live:
                if not prep <= begin < end <= wall:
                    raise ValueError('S9')
                jobs += 9
                parts = split(last, begin, end, v[9:]) + coverage(last, v[9:])
                parts += dispatch(last, begin, v[9:])
            elif begin or end:
                raise ValueError('CPU path')
            else:
                parts = [0.]*14
            overlap = max(0., min(end, closed)-max(begin, opened))
            if i:
                data[m].append([wall, cpu, 100*cpu/wall, prep, last-start, end-begin,
                                max(0., end-last), closed-opened, overlap,
                                max(0., end-closed) if closed else 0., *parts])
        if i == 0 and next(it, '') != 'checked CPU recovery':
            raise ValueError('fallback')
    if jobs != 900 or list(it) != [f'ledger {jobs} {jobs*6}']:
        raise ValueError('ledger')
    return data


def report(data):
    for m, samples in data.items():
        wall, cpu, *_ = zip(*samples)
        print(m, *(f'{median(v):.4f}' for v in zip(*samples)),
              'range, p95, CPU range', *(f'{v:.4f}' for v in
              (min(wall), max(wall), sorted(wall)[30], min(cpu), max(cpu))),
              'overlap', sum(row[8]>0 for row in samples),
              'hidden', sum(0 < row[7] <= row[8]+1e-7 for row in samples))
        if m != 'A':
            print('means tail, components, waves, unions, common, skew', *(f'{mean(v):.5f}' for v in
                  zip(*([row[6], *row[10:]] for row in samples))))
    for i in (0, 5, 7, 13, 17, 18, 22, 23):
        print('T-S median delta', i, '%.4f' % median(t[i]-s[i] for t,s in zip(data['T'],data['S'])))
    for m, ref in ('TA','SA','TS'):
        for index, label in enumerate(('wall','cpu')):
            ratios = [a[index]/b[index] for a,b in zip(data[m], data[ref])]
            print(m, ref, label, f'{100*(median(ratios)-1):+.2f}%',
                  sum(r < 1 for r in ratios), 'wins',
                  *(f'{100*(median(ratios[k::4])-1):+.2f}%' for k in range(4)))


if __name__ == '__main__':
    report(read(Path(__file__).with_name('tail8.txt').read_text().splitlines()))
