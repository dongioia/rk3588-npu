# SPDX-License-Identifier: MIT
"""Recompute the client-side resident HTTP comparison from the published samples."""
import json, statistics, sys
from pathlib import Path

def check(ok, label):
    if not ok:
        raise ValueError(label)

def summarize(data):
    result = {}
    for key in ('cpu', 'rocket'):
        rows = data[key]
        check([r['label'] for r in rows[:4]] == ['warm','g1a','g1b','g1c'], 'order')
        series = rows[1:4]
        for r in rows[:4]:
            check(r['prompt'] == 512 and r['output'] == 129 and r['finish'] == 'length', 'G1 length')
            check(r['cache'] == 0 and 0 < r['first'] < r['seconds'], 'G1 timing or cache')
            check(r['text_sha256'] == rows[0]['text_sha256'], 'unstable generation')
        metrics = {
            'first_s': [r['first'] for r in series],
            'request_s': [r['seconds'] for r in series],
            'after_first_ms': [1000*(r['seconds']-r['first'])/128 for r in series],
            'cpu_s': [r['cpu_seconds'] for r in series],
        }
        result[key] = {k: [min(v), statistics.median(v), max(v)] for k, v in metrics.items()}
    check(sum(data['irq_per_core']) == data['total_jobs'], 'device counters')
    check(len(data['rocket']) == 12, 'number of requests')
    for cpu, npu in zip(data['cpu'], data['rocket'], strict=True):
        check(cpu['label'] == npu['label'] and cpu['prompt'] == npu['prompt'], 'unpaired')
        check(cpu['cache'] == npu['cache'] == 0, 'cache')
        if npu['prompt'] < 128:
            check(npu['jobs'] == 516*(npu['prompt']+npu['output']-1), 'M1 count')
        check(npu['jobs'] == npu['irq'] > 0, 'IRQ')
    check(sum(r['irq'] for r in data['rocket']) == data['total_jobs'], 'total')
    result['cpu_over_rocket'] = {k: result['cpu'][k][1]/result['rocket'][k][1]
                                 for k in ('first_s','request_s','after_first_ms')}
    result['same_text'] = data['cpu'][0]['text_sha256'] == data['rocket'][0]['text_sha256']
    return result

if __name__ == '__main__':
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text())), indent=2))
