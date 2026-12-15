# SPDX-License-Identifier: MIT
"""Replay prompt-lookup proposals on a fixed sequence, without an accelerator."""
import json
import argparse
from pathlib import Path

EOS = {248044, 248046}


def proposer(policy):
    widths = {'off': (), 'r05': (2, 1), 'long': range(16, 2, -1),
              'strict': range(16, 7, -1)}[policy]
    first = {}
    indexed = 0

    def propose(history, remaining):
        nonlocal indexed
        if not widths or remaining <= 1:
            return []
        # An earlier match must have at least one known successor.
        for end in range(indexed, len(history)):
            for width in widths:
                if end >= width:
                    first.setdefault(tuple(history[end-width:end]), end)
        indexed = len(history)
        for width in widths:
            if width >= len(history):
                continue
            begin = first.get(tuple(history[-width:]))
            if begin is None:
                continue
            out = []
            for token in history[begin:begin + min(3, remaining-1)]:
                if token in EOS:
                    break
                out.append(token)
            return out
        return []
    return propose


def replay(prompt, output, policy):
    if not prompt or not output:
        raise ValueError('empty input')
    history = prompt + output[:1]
    propose = proposer(policy)
    trace = []
    i = 1
    while i < len(output):
        draft = propose(history, len(output)-i)
        accepted = 0
        for j, token in enumerate(draft):
            if token != output[i+j]:
                break
            accepted += 1
        take = accepted + 1
        trace.append([1+len(draft), accepted, take])
        history.extend(output[i:i+take])
        i += take
    return trace


def summary(pairs):
    result = {}
    for mode in ('off', 'r05', 'long', 'strict'):
        trace = [step for p, o in pairs for step in replay(p, o, mode)]
        result[mode] = dict(rounds=len(trace), proposed=sum(a-1 for a, _, _ in trace),
                            accepted=sum(b for _, b, _ in trace),
                            physical_rows=sum(1 << (a-1).bit_length() for a, _, _ in trace))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('windows', type=Path)
    parser.add_argument('generated', type=Path)
    parser.add_argument('--corpus', type=Path, help='continuous tokenized corpus JSON')
    args = parser.parse_args()
    windows = json.loads(args.windows.read_bytes())
    ids = json.loads(args.generated.read_bytes())
    if len(windows) != 32 or any(len(w) != 512 for w in windows) or len(ids) != 129:
        parser.error('expected 32 windows of 512 tokens and 129 generated IDs')
    report = dict(g1=summary([(windows[0], ids)]),
                  corpus=summary([(w[:257], w[257:]) for w in windows]))
    if args.corpus:
        tokens = json.loads(args.corpus.read_bytes())['tokens']
        if len(tokens) != 297193 or tokens[:16384] != sum(windows, []):
            parser.error('unexpected corpus or window order')
        report['remaining'] = summary([
            (tokens[i:i+257], tokens[i+257:i+512])
            for i in range(16384, len(tokens)-511, 512)])
    print(json.dumps(report, indent=2))
