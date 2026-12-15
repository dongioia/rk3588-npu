# SPDX-License-Identifier: MIT
"""Repeat the automatic Rocket policy checks on an isolated local server."""
import argparse
import hashlib
import json
from pathlib import Path

from resident_workloads import measure, tasks as workloads
from tail_sweep import FIXTURE


def schedule(prompt, tasks):
    yield 'warm', prompt, 129, False, False
    for n in (2, 6, 7, 8, 16, 127, 128, 129, 134, 135):
        yield f'auto-{n}', prompt[:n], 4, 'auto', False
        yield f'manual-{n}', prompt[:n], 4, n % 128 >= 7, False
    # The first three generated IDs are committed. The fourth remains pending.
    for n in (6, 7):
        tokens = prompt[:128] + [303, 279, 8961] + prompt[128:128+n]
        for mode, value in [('auto','auto'), ('manual',n >= 7)]:
            yield f'prime-{mode}-{n}', prompt[:128], 4, False, False
            yield f'hit-{mode}-{n}', tokens, 4, value, True
        yield f'reset-{n}', tokens, 4, 'auto', False
    for name in ('italiano', 'shell', 'codice', 'revisione', 'sintesi', 'json', 'dialogo', 'lungo'):
        yield name, tasks[name], 32, 'auto', False
    yield 'final', prompt, 129, 'auto', False


def verify(rows):
    for key, row in rows.items():
        expected = 131 if key.startswith('hit-') else 0
        if row['usage']['prompt_tokens_details']['cached_tokens'] != expected:
            raise ValueError(f'{key} did not reuse the expected number of tokens')
        peers = []
        if 'auto-' in key:
            peers.append(key.replace('auto-', 'manual-'))
        if key.startswith('hit-auto-'):
            peers.append('reset-' + key[-1])
        if key == 'warm':
            peers.append('final')
        for other in peers:
            peer = rows[other]
            if (row['text'] != peer['text'] or row['finish'] != peer['finish'] or
                    row['usage']['completion_tokens'] != peer['usage']['completion_tokens']):
                raise ValueError(f'{key} disagrees with {other}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    args = parser.parse_args()
    raw = args.prompt.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIXTURE:
        parser.error('expected the G1 fixture')
    prompt, = json.loads(raw)
    inputs = json.loads(args.inputs.read_bytes())
    if not isinstance(inputs, dict) or set(inputs) != set(workloads) or any(
        not isinstance(v, list) or not 0 < len(v) <= 4064 or
        any(type(t) is not int or t < 0 for t in v) for v in inputs.values()
    ):
        parser.error('expected the resident workload token windows')
    rows = {}
    for key, ids, limit, mode, cache in schedule(prompt, inputs):
        rows[key] = measure(args.port, args.pid, args.model, key, ids, limit,
                            batch_tail=mode, cache_prompt=cache)
        print(json.dumps(rows[key]), flush=True)
    verify(rows)


if __name__ == '__main__':
    main()
