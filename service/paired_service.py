# SPDX-License-Identifier: MIT
"""Recreate paired requests or summarize a complete local run."""
import argparse
import hashlib
import json
import math
import statistics
import struct
from pathlib import Path

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_window_ppl import INPUTS


def schedule(windows):
    if len(windows) != 32 or any(len(w) != 512 for w in windows):
        raise ValueError("expected 32 windows of 512 IDs")
    raw = b"".join(struct.pack("<512i", *w) for w in windows)
    if hashlib.sha256(raw).hexdigest() != INPUTS:
        raise ValueError("wrong corpus or order")
    prompt = windows[0]
    yield "warm", prompt, 129, False
    for i, window in enumerate(windows[1:4]):
        pair = [("novel", window[:256], 16, False), ("repeat", window[:64] * 4, 16, False)]
        controls = [("seed", prompt[:128], 1, False), ("reuse", prompt[:160], 16, True)]
        controls.insert(0 if i == 1 else 2, ("reset", prompt[:160], 16, False))
        for key, ids, limit, cache in (controls + pair[::-1] if i == 1 else pair + controls):
            yield f"{key}-{i}", ids, limit, cache
    yield "final", prompt, 129, False


def summarize(rows):
    by_key = {(r["backend"], r["label"]): r for r in rows}
    keys = ("novel", "repeat", "reuse", "reset")
    if len(rows) != 24 or len(by_key) != 24:
        raise ValueError("expected 24 distinct measured requests")
    result = {}
    for key in keys:
        result[key] = {
            "matching_text": sum(by_key["cpu", f"{key}-{i}"]["text_sha256"]
                                 == by_key["rocket", f"{key}-{i}"]["text_sha256"] for i in range(3)),
        }
        for backend in ("cpu", "rocket"):
            sample = [by_key[backend, f"{key}-{i}"] for i in range(3)]
            for i, row in enumerate(sample):
                other = by_key["rocket" if backend == "cpu" else "cpu", row["label"]]
                if row["input_sha256"] != other["input_sha256"]:
                    raise ValueError("unpaired input")
                if not (0 < row["first"] <= row["seconds"] and math.isfinite(row["seconds"])):
                    raise ValueError("invalid event times")
                if row["output_tokens"] != 16 or row["finish"] != "length":
                    raise ValueError("unequal generation length")
                if row["cached"] != (128 if key == "reuse" else 0):
                    raise ValueError("unexpected cache count")
                if key == "reuse":
                    reset = by_key[backend, f"reset-{i}"]
                    if any(row[k] != reset[k] for k in ("input_sha256", "text_sha256")):
                        raise ValueError("cache control mismatch")
            result[key][backend] = {
                "first": statistics.median(r["first"] for r in sample),
                "after_first": statistics.median(r["seconds"] - r["first"] for r in sample),
                "seconds": statistics.median(r["seconds"] for r in sample),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--schedule", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.data.read_bytes())
    print(json.dumps(list(schedule(data)) if args.schedule else summarize(data), indent=2))
