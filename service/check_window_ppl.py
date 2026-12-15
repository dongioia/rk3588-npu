"""Recompute paired perplexities from per-window negative log likelihood sums."""
import json
import math
import sys
from pathlib import Path

INPUTS = "144ad3036ab7e7a93238484cfc1920d2a0458b53d0fac043f1fb59d1db8c3c3e"
TARGETS = "e5b7700fb6e076d3cbd7df6242103e1831b6404db13a6dddc3fd76797bc81a44"


def summarize(data):
    if (data["inputs_i32le_sha256"], data["targets_i32le_sha256"],
            data["target_positions_zero_based_inclusive"]) != (INPUTS, TARGETS, [257, 511]):
        raise ValueError("unexpected inputs, targets or scoring interval")
    lanes = data["nll_sum_by_window"]
    if set(lanes) != {"cpu-q4", "cpu-q8", "bsp-open", "rocket"}:
        raise ValueError("missing or unexpected backend")
    means = {}
    for name, values in lanes.items():
        if len(values) != 32 or any(type(v) not in (int, float) or
                                    not math.isfinite(v) or v < 0 for v in values):
            raise ValueError(f"{name} needs 32 finite, nonnegative sums")
        means[name] = math.fsum(values) / (32 * 255)
    comparisons = {}
    for ref, values in lanes.items():
        if ref != "rocket":
            # Drop the same window on both paths. Consecutive windows can
            # be correlated, so this is a sensitivity range, not a CI.
            differences = [x - y for x, y in zip(lanes["rocket"], values)]
            omitted = [100 * math.expm1(math.fsum(differences[:i] + differences[i + 1:])
                                        / (31 * 255)) for i in range(32)]
            comparisons[ref] = {
                "omit_one_range_percent": [min(omitted), max(omitted)],
                "ppl_delta_percent": 100 * math.expm1(means["rocket"] - means[ref]),
                "windows_lower_nll": sum(x < y for x, y in zip(lanes["rocket"], values)),
            }
    return {"targets": 8160, "ppl": {k: math.exp(v) for k, v in means.items()},
            "rocket_vs_reference": comparisons}


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_bytes())), indent=2))
