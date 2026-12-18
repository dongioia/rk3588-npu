# SPDX-License-Identifier: MIT
"""Compare raw little-endian F32 traces, without publishing any activations."""
from pathlib import Path
import numpy as np
import sys
import json


def compare(reference, actual, hidden=True):
    rows = []
    for n in (8, 128):
        for step in range(3):
            prefix = f"{n}_{step}_"
            def delta(name, size):
                a, b = [np.fromfile(p/(prefix+name), dtype="<f4") for p in (reference, actual)]
                if any(x.size != size or not np.isfinite(x).all() for x in (a, b)):
                    raise ValueError(prefix+name)
                d = np.abs(a.astype(np.float64)-b)
                return float(d.max()), int(a.argmax()) == int(b.argmax()), float(np.mean(d))
            err, match, mae = delta("logits", 200058)
            row = dict(prompt=n, step=step, max_error=err, top1_match=match, mean_error=mae)
            if hidden:
                errors = [delta(f"l_out-{i}", 2304*(n if step == 0 else 1))[0] for i in range(48)]
                row.update(max_hidden=max(errors), divergent_slots=[i for i,e in enumerate(errors) if e>0])
            rows.append(row)
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] not in ("trace", "logits"):
        raise SystemExit("compare.py REFERENCE ACTUAL trace|logits")
    rows = compare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "trace")
    print(json.dumps(rows, allow_nan=False))
    if not all(r["top1_match"] and r["max_error"] <= 1e-3 and r.get("max_hidden", 0) <= 1e-3 for r in rows):
        raise SystemExit(1)
