# SPDX-License-Identifier: MIT
"""Compare short Rocket tails in a supervised resident server."""
import argparse
import hashlib
import json
from pathlib import Path

from resident_workloads import measure

LENGTHS = (2, 4, 5, 6, 7, 8, 16, 134, 135, 136)
FIXTURE = '0741f361b9d90549d5c21869b12d7e3d2c72d92822aa8723ac417578f398d079'


def schedule(prompt):
    yield 'warm-0-0', prompt, 129, False
    for rep in range(1, 4):
        for i, size in enumerate(LENGTHS):
            first = (i + rep) % 2 == 0
            for batch in (first, not first):
                yield f'{size}-{rep}-{int(batch)}', prompt[:size], 4, batch
    yield 'final-0-1', prompt, 129, True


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
    for label, ids, limit, batch in schedule(prompt):
        result = measure(args.port, args.pid, args.model, label, ids, limit, batch_tail=batch)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
