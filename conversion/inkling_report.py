# SPDX-License-Identifier: MIT
"""Reduce private Inkling CPU logs to aggregate results."""
import hashlib
import json
import math
from pathlib import Path
import sys


def require(cond):
    if not cond:
        raise ValueError('incomplete or inconsistent measurement')


def read(path):
    stream = iter((path / 'data.log').read_text().splitlines())

    def row(label, n):
        fields = next(stream, '').split()
        require(len(fields) == n + 1 and fields[0] == label)
        return fields[1:]

    adv, elapsed, vocab, faults = row('open', 4)
    require(0 < float(elapsed) < math.inf and int(vocab) > 0 and int(faults) >= 0)
    result = dict(advice_rc=int(adv), open_s=float(elapsed), vocab=int(vocab),
                  opening_major_faults=int(faults), runs=[])
    digest = (path / 'input.sha').read_text().strip()
    require(len(digest) == 64 and len(bytes.fromhex(digest)) == 32)
    result['input_sha256'] = digest
    for ctx in (2048, 4096):
        for run in (0, 1):
            c, r, pre, dec, major, peak = row('timing', 6)
            require((int(c), int(r)) == (ctx, run))
            ids = row('ids', 17)
            require(all(0 <= int(x) < int(vocab) for x in ids))
            a, b, nll, hits, rss = row('score', 5)
            require((a, b) == (c, r) and 0 <= int(hits) <= 128)
            require(0 <= float(nll) < math.inf and int(major) >= 0 and int(rss) >= int(peak) > 0)
            require(all(0 < float(x) < math.inf for x in (pre, dec)))
            suffix = next((i for i, t in enumerate(reversed(ids)) if t != ids[-1]), 17)
            result['runs'].append(dict(context=ctx, run=run, prompt_s=float(pre),
                decode_seconds=float(dec), tokens_per_s=16/float(dec), major_faults=int(major),
                process_peak_kib=int(rss), nll=float(nll), ppl=math.exp(float(nll)/128),
                hits=int(hits), greedy_sha256=hashlib.sha256(' '.join(ids).encode()).hexdigest(),
                final_run=suffix))
    require(next(stream, None) is None)
    samples = [s.split() for s in (path/'samples').read_text().splitlines()]
    require(len(samples) >= 2 and all(len(s)==4 for s in samples))
    require(all(0 < int(t) < 80000 and int(m) >= 5242880 and swap == samples[0][3]
                for _, t, m, swap in samples))
    require((path/'exit').read_text().strip() == '0')
    result['peak_millicelsius'] = max(int(s[1]) for s in samples)
    result['min_available_kib'] = min(int(s[2]) for s in samples)
    result['repeatable'] = all(
        a['hits'] == b['hits'] and a['greedy_sha256'] == b['greedy_sha256']
        and math.isclose(a['nll'], b['nll'], rel_tol=1e-6)
        for a,b in zip(result['runs'][::2], result['runs'][1::2]))
    return result


if __name__ == '__main__':
    rows = [read(Path(p)) for p in sys.argv[1:]]
    require(1 <= len(rows) <= 2 and len({(r['input_sha256'], r['vocab']) for r in rows}) == 1)
    print(json.dumps(rows, indent=2, allow_nan=False))
