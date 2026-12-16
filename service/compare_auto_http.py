# SPDX-License-Identifier: MIT
"""Join archived service timings by prompt and verify the Rocket controls."""
import json
import math
from pathlib import Path
from statistics import median

CASES = ("italiano", "shell", "codice", "revisione", "sintesi", "json", "dialogo", "lungo")


def index(rows):
    selected = [r for r in rows if r["label"] in CASES]
    result = {r["label"]: r for r in selected}
    if len(selected) != len(CASES) or set(result) != set(CASES):
        raise ValueError("missing or duplicate application case")
    return result


def compare(resident, policy, measurements):
    cpu, old = index(resident["cpu"]), index(resident["rocket"])
    auto, times = index(policy["requests"]), index(measurements)
    result = {}
    for key in CASES:
        c, r, a, t = cpu[key], old[key], auto[key], times[key]
        if (not c["input_sha256"] == r["input_sha256"] == t["input_sha256"]
                or not c["prompt"] == r["prompt"] == a["tokens"]
                or any((c["cache"], r["cache"], a["cached"])) or a["mode"] != "auto"):
            raise ValueError(f"{key}: prompt or policy changed")
        if (r["text_sha256"] != a["text_sha256"] or r["output"] != t["output"]
                or r["finish"] != a["finish"]):
            raise ValueError(f"{key}: Rocket output changed")
        for row in (c, r, t):
            if not (0 < row["first"] <= row["seconds"] and math.isfinite(row["seconds"])):
                raise ValueError(f"{key}: invalid timing")
        equal = (c["text_sha256"] == a["text_sha256"] and c["output"] == t["output"]
                 and c["finish"] == a["finish"])
        result[key] = dict(same_response=equal, cpu_over_auto=c["seconds"] / t["seconds"],
                           first_faster=t["first"] < c["first"],
                           tail_cpu=c["seconds"] - c["first"], tail_auto=t["seconds"] - t["first"])
    return result


def cache_pairs(rows):
    lookup = {r["label"]: r for r in rows}
    pairs = []
    if len(lookup) != len(rows):
        raise ValueError("duplicate cache case")
    for size in (6, 7, 8, 16):
        for rep in (1, 2, 3):
            suffix = f"{size}-{rep}-{int(size >= 7)}"
            hit, reset = (lookup[k + suffix] for k in ("reuse-", "cold-"))
            if (hit["cache"] != 128 or reset["cache"] != 0 or hit["prompt"] != 128 + size
                    or any(hit[k] != reset[k] for k in ("ids", "text_sha256", "finish", "prompt"))
                    or reset["jobs"] - hit["jobs"] != 1119):
                raise ValueError(f"{suffix}: invalid cache pair")
            pairs.append(reset["first_s"] - hit["first_s"])
    return median(pairs)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "results"

    def load(name):
        return json.loads((root / (name + ".json")).read_bytes())

    rows = compare(load("resident-http"), load("auto-tail"), load("auto-http"))
    print(json.dumps(rows, indent=2))
    print("Median seconds saved on first text:", cache_pairs(load("cache-sweep")["requests"]))
