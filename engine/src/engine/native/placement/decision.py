# SPDX-License-Identifier: AGPL-3.0-only
"""Offline review of a proposed placement. No device or model access."""
import json
import math
import random
import statistics
import sys
from pathlib import Path


def finish(nodes, available=None):
    """Topologically sorted operations. Overlapping spans need distinct resources."""
    free = dict(available or {})
    end = {}
    if not all(math.isfinite(v) and v >= 0 for v in free.values()):
        raise ValueError('initial availability')
    for key, resources, parents, duration in nodes:
        if not resources or key in end or not math.isfinite(duration) or duration < 0:
            raise ValueError('node or duration')
        if any(parent not in end for parent in parents):
            raise ValueError('missing predecessor')
        ready = max((end[parent] for parent in parents), default=0)
        start = max(ready, max(free.get(d, 0) for d in resources))
        end[key] = start + duration
        free.update((d, end[key]) for d in resources)
    if not end:
        raise ValueError('empty graph')
    return end


def percentile95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def review(scenario, seed=3588):
    """One held-out text, one shape, same model and synchronized state."""
    if not all(scenario.get(k) is True for k in
               ['exact', 'full_graph', 'clocks', 'a76_only', 'held_out',
                'memory_ok', 'same_state', 'resident']):
        return {'decision': 'keep', 'reason': 'missing or failed prerequisite'}
    phase = scenario['metric']
    if phase not in ('prefill', 'decode'):
        raise ValueError('metric')
    other = 'decode' if phase == 'prefill' else 'prefill'
    blocks = scenario['blocks']
    rows = [r for block in blocks for r in block]
    if len(rows) < 30 or len(blocks) < 15:
        return {'decision': 'keep', 'reason': 'insufficient paired blocks'}
    if any(len(block) != 2 for block in blocks):
        raise ValueError('expected two pairs per block')
    for row in rows:
        for mode in ('stock','cpu','candidate'):
            sample = row[mode]
            if any(not math.isfinite(sample[k]) or sample[k] <= 0
                   for k in ('prefill','decode','total')):
                raise ValueError('invalid timing')
            if sample['total'] + 1e-6 < sample['prefill'] + sample['decode']:
                raise ValueError('inconsistent total')
    rng = random.Random(seed)
    passed = True
    stats = {}
    for control in ('stock','cpu'):
        def ratio(r, key):
            return r['candidate'][key] / r[control][key]
        def p95_ratio(pairs):
            return percentile95([r['candidate']['total'] for r in pairs]) / percentile95(
                [r[control]['total'] for r in pairs])
        speed = 1 - statistics.median(ratio(r, phase) for r in rows)
        rest = statistics.median(ratio(r, other) for r in rows)
        tail = p95_ratio(rows)
        boot = []
        for _ in range(2000):
            pairs = [r for b in rng.choices(blocks, k=len(blocks)) for r in b]
            boot.append((1-statistics.median(ratio(r, phase) for r in pairs),p95_ratio(pairs)))
        gains, tails = (sorted(x) for x in zip(*boot))
        stats[control] = dict(gain=speed, interval=[gains[49],gains[1949]],
                              other_ratio=rest, p95_ratio=tail, p95_ratio_upper=tails[1949])
        passed &= (speed >= .05 and gains[49] > 0 and rest <= 1.02 and
                   tail <= 1.02 and tails[1949] <= 1.02)
    return dict(decision='eligible' if passed else 'keep', controls=stats)


if __name__ == '__main__':
    print(json.dumps(review(json.loads(Path(sys.argv[1]).read_text())), indent=2))
