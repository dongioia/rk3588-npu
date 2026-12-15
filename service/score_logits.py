# SPDX-License-Identifier: MIT
"""Stream aligned FP32 little-endian logits and score in binary64."""
import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import sys


def row(stream, width, digest):
    raw = stream.read(width * 4)
    if len(raw) != width * 4:
        raise ValueError('truncated row')
    digest.update(raw)
    values = array.array('f', raw)
    if sys.byteorder != 'little':
        values.byteswap()
    if not all(map(math.isfinite, values)):
        raise ValueError('nonfinite logit')
    return values


def normalize(values):
    peak = max(values)
    centered = [x - peak for x in values]
    z = math.log(math.fsum(map(math.exp, centered)))
    return values.index(peak), [x - z for x in centered]


def compare(ref, actual, width, targets):
    if type(width) is not int or width < 2 or not isinstance(targets, list) or not targets:
        raise ValueError('invalid shape')
    hashes = [hashlib.sha256(), hashlib.sha256()]
    scores = []
    for target in targets:
        if type(target) is not int or not 0 <= target < width:
            raise ValueError('invalid target')
        a = row(ref, width, hashes[0])
        b = row(actual, width, hashes[1])
        i, p = normalize(a)
        j, q = (i, p) if a == b else normalize(b)
        kl = 0.0 if p is q else math.fsum(
            math.exp(x) * (x - y) for x, y in zip(p, q))
        scores.append((i, j, -p[target], -q[target], kl))
    if ref.read(1) or actual.read(1):
        raise ValueError('extra data after last target')
    n = len(scores)
    means = [math.fsum(r[k] for r in scores) / n for k in (2, 3, 4)]
    return dict(rows=n, vocab=width, sha256=[h.hexdigest() for h in hashes],
                top1_matches=sum(i == j for i, j, *_ in scores),
                target_hits=[sum(r[k] == t for r, t in zip(scores, targets)) for k in (0, 1)],
                mean_nll=means[:2], mean_kl_ref_to_actual=means[2],
                perplexity=[math.exp(x) if x <= math.log(sys.float_info.max) else None for x in means[:2]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'actual', 'targets'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--vocab', type=int, required=True)
    args = parser.parse_args()
    raw = args.targets.read_bytes()
    with args.reference.open('rb') as a, args.actual.open('rb') as b:
        result = compare(a, b, args.vocab, json.loads(raw))
    result['targets_sha256'] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
