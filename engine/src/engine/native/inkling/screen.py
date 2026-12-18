# SPDX-License-Identifier: AGPL-3.0-only
"""Summarize calibrate.cpp output without recording weights or expert IDs."""
import json
import math
import statistics
import sys
from pathlib import Path


def summarize(lines):
    routes, rows = {}, {}
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "routes":
            slot, *hits = map(int, fields[1:])
            if (slot in routes or len(hits) != 128 or sum(hits) != 1024
                    or min(hits) < 0 or max(hits) > 128):
                raise ValueError("routing counts")
            routes[slot] = hits
        if fields[0] == "matrix":
            _, layer, name, kind, bits, n, v, a, b, t, size, source = fields
            key = int(layer), name, int(bits)
            if key in rows:
                raise ValueError("duplicate matrix")
            a, b, t = map(float, (a, b, t))
            n, v, size, source = map(int, (n, v, size, source))
            if not (all(map(math.isfinite, (a, b, t))) and a >= 0 and
                    (b >= 0 or (b == -1 and v == 0)) and t > 0 and
                    min(size, source) > 0 and 4 <= n <= 64 and 0 <= v <= 64):
                raise ValueError("invalid calibration")
            rows[key] = dict(layer=int(layer), matrix=name, ggml=kind, bits=int(bits),
                             fit=n, check=v, fit_l2=a, check_l2=b, conversion_s=t,
                             packed_bytes=size, source_bytes=source,
                             eligible=v >= 4 and max(a, b) <= 0.03)
    names = ("ffn_gate_up_exps", "ffn_down_exps")
    expected = {(i, name, w) for i in range(24) for name in names for w in (4, 8)}
    if set(routes) != set(range(48)) or set(rows) != expected:
        raise ValueError("incomplete prompt")
    for layer in range(24):
        counts = {(rows[layer, name, w]["fit"], rows[layer, name, w]["check"])
                  for name in names for w in (4, 8)}
        if len(counts) != 1 or sum(counts.pop()) not in routes[layer]:
            raise ValueError("inconsistent sample counts")
    coverage = {}
    for k in (1, 4, 8, 16, 32, 64):
        total = sum(sum(sorted(r, reverse=True)[:k]) for r in routes.values())
        coverage[k] = total / (48 * 1024)
    result = dict(oracle_top_k_fraction=coverage,
                  median_active=statistics.median(sum(x > 0 for x in r) for r in routes.values()))
    for w in (4, 8):
        group = [r for r in rows.values() if r["bits"] == w]
        result[f"w{w}"] = dict(
            eligible=sum(r["eligible"] for r in group),
            checked=sum(r["check"] >= 4 for r in group),
            median_check_l2=statistics.median(r["check_l2"] for r in group if r["check"] >= 4),
            packed_bytes=sum(r["packed_bytes"] for r in group),
            source_bytes=sum(r["source_bytes"] for r in group),
            conversion_s=sum(r["conversion_s"] for r in group))
    return dict(summary=result, projections=list(rows.values()))


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1]).read_text().splitlines()),
                     indent=2, allow_nan=False))
