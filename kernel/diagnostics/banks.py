# SPDX-License-Identifier: GPL-2.0-only
"""Read only the kernel log delta from one guarded six-chain run."""
import re
import argparse
from pathlib import Path

FIELDS = ('cna', 'coreop', 'dpu', 'rdma')
PAIR = r'([0-9a-f]{1,8})/([0-9a-f]{1,8})'
ROW = re.compile(
    r'([012]) kick=(\d+) gen=(\d+) edge=(start|irq) ns=(\d+) span=(\d+)'
    + ''.join(' ' + unit + '=' + PAIR for unit in FIELDS)
)


def decode(lines, *, parity=False, balanced_steps=None):
    if balanced_steps is not None and (parity or not 1 <= balanced_steps <= 6):
        raise ValueError('invalid balanced prefix')
    count = 6 if balanced_steps is None else balanced_steps
    steps = (1, 2, 3, 2, 1) if parity else (1,) * 5
    streams = [[], [], []]
    for line in lines:
        if 'banks core=' not in line:
            continue
        row = ROW.fullmatch(line.partition('banks core=')[2].strip())
        if not row:
            raise ValueError('malformed bank record')
        core, kick, gen, edge, ns, span, *values = row.groups()
        streams[int(core)].append((int(kick), int(gen), edge, int(ns),
                                   int(span), tuple(int(v, 16) for v in values)))
    pairs = []
    for core, rows in enumerate(streams):
        if len(rows) != 2 * count:
            raise ValueError(f'core {core} has {len(rows)} samples')
        for i, (kick, gen, edge, ns, span, values) in enumerate(rows):
            if edge != ('irq' if i % 2 else 'start') or span <= 0 or kick < 1:
                raise ValueError('invalid edge or counter')
            if balanced_steps is not None:
                if any(values[::2]) or any(v & 0x10001 for v in values[1::2]):
                    raise ValueError('unexpected status or bank')
                if i and edge == 'start' and values != rows[i-1][-1]:
                    raise ValueError('bank registers changed between submissions')
            if i == 0:
                continue
            prev, epoch, _, when, duration, old = rows[i-1]
            step = 0 if i % 2 else steps[i // 2 - 1]
            if ns < when + duration or epoch != gen or kick != prev + step:
                raise ValueError('overlap, reset, resume or intervening kick')
            if edge == 'start':
                pairs.append((core, prev, kick, old, values))
    return pairs


def main(path, parity):
    for core, prev, kick, old, new in decode(Path(path).read_text().splitlines(), parity=parity):
        for i, unit in enumerate(FIELDS):
            s, p = old[2*i:2*i+2]
            t, q = new[2*i:2*i+2]
            print(core, prev, kick, unit, f'{s:08x}/{p:08x}', f'{t:08x}/{q:08x}',
                  f'pointer={p & 1}->{q & 1}', f'executer={p >> 16 & 1}->{q >> 16 & 1}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path')
    parser.add_argument('--parity', action='store_true',
                        help='require exactly 0,1,2,1,0 intervening kicks per core')
    args = parser.parse_args()
    main(args.path, args.parity)
