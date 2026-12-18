# SPDX-License-Identifier: MIT
"""Summarize W4 results, requiring the same sources and rows on replay."""
import argparse
import json
import math
from pathlib import Path
import re


def keyed(data, key):
    result = {item[key]: item for item in data}
    if not result or len(result) != len(data):
        raise ValueError(f"empty or duplicate {key}")
    return result


def compare(reference, replay):
    ref = keyed(reference, "source_sha256")
    runs = keyed(replay, "source_sha256")
    if ref.keys() != runs.keys():
        raise ValueError("model digest mismatch")
    result = {}
    for sha, model in runs.items():
        if not re.fullmatch("[a-f0-9]{64}", sha) or ref[sha]["architecture"] != model["architecture"]:
            raise ValueError("invalid model identity")
        expected = keyed(ref[sha]["samples"], "name")
        samples = keyed(model["samples"], "name")
        if expected.keys() != samples.keys() or len(samples) != 9:
            raise ValueError("sample mismatch")
        for key, row in samples.items():
            prior = expected[key]
            if (row["k"] != prior["k"] or row["native_sha256"] != prior["native_sha256"]
                    or not re.fullmatch("[a-f0-9]{64}", row["native_sha256"])
                    or row["improved_rows"] != prior["improved_rows"]
                    or not 0 <= row["improved_rows"] <= 128
                    or not 0 <= row["fitted"] <= row["baseline"]):
                raise ValueError(f"invalid or changed layout: {key}")
            for name in ("energy", "baseline", "fitted"):
                if not math.isfinite(row[name]) or not math.isclose(row[name], prior[name], rel_tol=1e-8):
                    raise ValueError(f"changed {name}: {key}")
        energy, base, fit = (math.fsum(r[k] for r in samples.values())
                             for k in ("energy", "baseline", "fitted"))
        if min(energy, base) <= 0:
            raise ValueError("undefined relative error")
        result[sha] = dict(architecture=model["architecture"], before=math.sqrt(base / energy),
                           after=math.sqrt(fit / energy), reduction=1 - math.sqrt(fit / base),
                           improved_rows=sum(r["improved_rows"] for r in samples.values()))
    return result


if __name__ == "__main__":
    default = Path(__file__).with_name("scale_probe.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, nargs="?", default=default)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(default.read_bytes()), json.loads(args.replay.read_bytes())), indent=2))
