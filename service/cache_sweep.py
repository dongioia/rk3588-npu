# SPDX-License-Identifier: MIT
"""Check exact live-prefix reuse on an isolated resident Rocket server."""
import argparse
import hashlib
import json
from pathlib import Path

from resident_workloads import measure
from tail_sweep import FIXTURE


def schedule(prompt):
    """Yield label, IDs, limit, batch flag and cache flag in execution order."""
    yield 'warm', prompt, 129, False, False
    for rep in (1, 2, 3):
        for size in (6, 7, 8, 16):
            first = (rep + size) % 2 == 0
            for batch in (first, not first):
                key = f'{size}-{rep}-{int(batch)}'
                yield 'prime-' + key, prompt[:128], 1, False, False
                yield 'reuse-' + key, prompt[:128 + size], 4, batch, True
                yield 'cold-' + key, prompt[:128 + size], 4, batch, False
    changed = prompt[:135]
    changed[127] = (changed[127] + 1) % 128
    for case, ids in [('changed', changed), ('repeat', prompt[:128]),
                      ('shorter', prompt[:127]), ('disabled', prompt[:135])]:
        yield 'seed-' + case, prompt[:128], 1, False, False
        yield 'probe-' + case, ids, 4, True, case != 'disabled'
        yield 'control-' + case, ids, 4, True, False
    yield 'final', prompt, 129, True, False


def check(row, cold=None):
    label = row['label']
    expected = 128 if label.startswith('reuse-') else 0
    used = row['usage']['prompt_tokens_details']['cached_tokens']
    if used != expected:
        raise ValueError(f'{label} reused {used}, expected {expected}')
    if cold is not None:
        for field in ('text', 'finish'):
            if row[field] != cold[field]:
                raise ValueError(f'{label} changed {field}')
        for field in ('completion_tokens', 'prompt_tokens'):
            if row['usage'][field] != cold['usage'][field]:
                raise ValueError(f'{label} changed {field}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt', type=Path, required=True)
    args = parser.parse_args()
    raw = args.prompt.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIXTURE:
        parser.error('expected the 512-token G1 fixture')
    prompt, = json.loads(raw)
    previous = None
    for label, ids, limit, batch, cache in schedule(prompt):
        result = measure(args.port, args.pid, args.model, label, ids, limit,
                         batch_tail=batch, cache_prompt=cache)
        print(json.dumps(result), flush=True)
        check(result)
        if label.startswith(('cold-', 'control-')):
            check(previous, result)
        previous = result


if __name__ == '__main__':
    main()
