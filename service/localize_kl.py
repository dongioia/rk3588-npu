# SPDX-License-Identifier: MIT
"""Attribute KL by prediction on two aligned G1 logit streams."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from score_logits import normalize, row


def localize(reference, candidate, width, targets):
    if not targets or width < 2:
        raise ValueError('empty comparison')
    hashes = [hashlib.sha256(), hashlib.sha256()]
    records = []
    for pos, target in enumerate(targets, 1):
        a, p = normalize(row(reference, width, hashes[0]))
        b, q = normalize(row(candidate, width, hashes[1]))
        if type(target) is not int or target != b:
            raise ValueError(f'candidate diverged from supplied trace at {pos}')
        kl = math.fsum(math.exp(x)*(x-y) for x, y in zip(p, q))
        records.append(dict(position=pos, reference=a, candidate=b, kl=kl,
                            p_ref_choice=math.exp(p[a]), q_ref_choice=math.exp(q[a]),
                            p_candidate_choice=math.exp(p[b]), q_candidate_choice=math.exp(q[b])))
    if reference.read(1) or candidate.read(1):
        raise ValueError('extra logit data')
    total = math.fsum(r['kl'] for r in records)
    changed = [r for r in records if r['reference'] != r['candidate']]
    same = [r for r in records if r['reference'] == r['candidate']]
    return dict(sha256=[h.hexdigest() for h in hashes], rows=len(records),
                mean_kl=total/len(records), changed=len(changed),
                changed_fraction=math.fsum(r['kl'] for r in changed)/total if total > 0 else None,
                matched_mean_kl=math.fsum(r['kl'] for r in same)/len(same) if same else None,
                largest=sorted(records, key=lambda r: -r['kl'])[:10],
                disagreements=changed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'candidate', 'targets'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ids = json.loads(args.targets.read_bytes())
    if not isinstance(ids, list) or len(ids) != 129:
        parser.error('expected 129 G1 output IDs')
    with args.reference.open('rb') as a, args.candidate.open('rb') as b:
        print(json.dumps(localize(a, b, 248320, ids), indent=2, allow_nan=False))
