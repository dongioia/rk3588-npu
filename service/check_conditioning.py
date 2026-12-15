# SPDX-License-Identifier: MIT
"""Find the usable part of a free-running trace for scoring a fixed continuation."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from score_logits import normalize, row


def valid_length(generated, targets):
    if not generated or not targets:
        raise ValueError('empty sequence')
    # The first wrong prediction still has the right input history.
    for i, (a, b) in enumerate(zip(generated, targets), 1):
        if a != b:
            return i
    return min(len(generated), len(targets))


def inspect(stream, generated, targets, width, candidate=False):
    eligible = valid_length(generated, targets)
    digest = hashlib.sha256()
    loss = []
    hits = 0
    for i, token in enumerate(generated):
        best, probs = normalize(row(stream, width, digest))
        if candidate and best != token:
            raise ValueError(f'wrong greedy trace at {i+1}')
        if i < eligible:
            target = targets[i]
            if type(target) is not int or not 0 <= target < width:
                raise ValueError('invalid corpus target')
            loss.append(-probs[target])
            hits += best == target
    if stream.read(1):
        raise ValueError('trailing logits')
    return dict(sha256=digest.hexdigest(), eligible=eligible, hits=hits,
                excluded=len(generated)-eligible, target_nll=loss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('windows', 'prompt', 'generated', 'reference', 'candidate'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    windows = json.loads(args.windows.read_bytes())
    prompt, = json.loads(args.prompt.read_bytes())
    ids = json.loads(args.generated.read_bytes())
    if (len(windows) != 32 or windows[0] != prompt or len(ids) != 129 or
            any(len(w) != 512 for w in windows) or
            any(type(t) is not int or not 0 <= t < 248320 for w in windows+[ids] for t in w)):
        parser.error('expected the G1 fixture and 32 corpus windows')
    def fingerprint(start):
        h = hashlib.sha256()
        for w in windows:
            for t in w[start:]:
                h.update(struct.pack('<i', t))
        return h.hexdigest()
    source = next((i for i in range(len(prompt) - len(ids) + 1)
                   if prompt[i:i+len(ids)] == ids), None)
    result = dict(first_exact_copy_offset=source, inputs_i32le=fingerprint(0), targets_i32le=fingerprint(257))
    if (result['inputs_i32le'] != '144ad3036ab7e7a93238484cfc1920d2a0458b53d0fac043f1fb59d1db8c3c3e'
            or result['targets_i32le'] != 'e5b7700fb6e076d3cbd7df6242103e1831b6404db13a6dddc3fd76797bc81a44'):
        parser.error('unexpected corpus or target order')
    for key in ('reference', 'candidate'):
        with getattr(args, key).open('rb') as f:
            result[key] = inspect(f, ids, windows[1], 248320, key == 'candidate')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
