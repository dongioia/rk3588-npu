# SPDX-License-Identifier: MIT
"""Compare cross-position cosines without assuming matching feature coordinates."""
import argparse
import array
import itertools
import json
import math
from pathlib import Path
import struct
import sys

POSITIONS = (24, 25, 26, 30, 31, 32)
WIDTH = 2560


def vector(f):
    data = array.array('f', f.read(WIDTH * 4))
    if sys.byteorder != 'little':
        data.byteswap()
    length = math.hypot(*data)
    if len(data) != WIDTH or not 0 < length < math.inf:
        raise ValueError('bad hidden vector')
    return [x / length for x in data]


def load_trace(f):
    rows = {}
    for position in POSITIONS:
        for layer in range(33):
            if f.read(8) != struct.pack('<II', 511 + position, layer):
                raise ValueError('unexpected trace order')
            rows[position, layer] = vector(f)
    if f.read(1):
        raise ValueError('trailing trace data')
    return rows


def compare(reference, trace):
    if reference.stat().st_size != 33 * 129 * WIDTH * 4:
        raise ValueError('expected 33 x 129 x 2560 FP32 reference')
    with trace.open('rb') as f:
        rows = load_trace(f)
    result = []
    with reference.open('rb') as f:
        # Transformers returns the normalized final state. The trace ends
        # before final RMSNorm, so the last two tensors are not comparable.
        for layer in range(32):
            ref = {}
            for pos in POSITIONS:
                f.seek((layer * 129 + pos - 1) * WIDTH * 4)
                ref[pos, layer] = vector(f)
            gaps = []
            focus = {}
            for a, b in itertools.combinations(POSITIONS, 2):
                def cosine(data):
                    return math.fsum(x*y for x, y in zip(data[a, layer], data[b, layer]))
                x, y = cosine(ref), cosine(rows)
                gaps.append(abs(x - y))
                if (a, b) == (26, 32):
                    focus = dict(fp32=x, rocket=y)
            result.append(dict(layer=layer, mean=math.fsum(gaps)/len(gaps), maximum=max(gaps),
                               pair_26_32=focus))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('trace', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.trace), indent=2))
