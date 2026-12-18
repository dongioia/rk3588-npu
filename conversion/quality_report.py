# SPDX-License-Identifier: MIT
"""Pool per-window scores only when the token streams match."""
import argparse
import json
import math
from pathlib import Path
import re


def compare(data):
    runs = data["runs"]
    if set(runs) != {"source", "direct", "fit"}:
        raise ValueError("expected F16, direct and fitted variants")
    if len({r["input_sha256"] for r in runs.values()}) != 1:
        raise ValueError("token mismatch")
    if len({r["gguf_sha256"] for r in runs.values()}) != 3:
        raise ValueError("duplicate model")
    metrics = {}
    for key, row in runs.items():
        if not all(re.fullmatch("[a-f0-9]{64}", row[k]) for k in ("input_sha256", "gguf_sha256")):
            raise ValueError("invalid digest")
        samples = row["windows"]
        if len(samples) != 8:
            raise ValueError("incomplete run")
        for i, sample in enumerate(samples):
            if (sample["index"] != i or type(sample["hits"]) is not int
                    or not 0 <= sample["hits"] <= 255 or not math.isfinite(sample["nll"])
                    or sample["nll"] < 0):
                raise ValueError("invalid window")
        metrics[key] = dict(ppl=math.exp(math.fsum(s["nll"] for s in samples) / 2040),
                            hits=sum(s["hits"] for s in samples))
    d, f = metrics["direct"], metrics["fit"]
    return dict(metrics=metrics, targets=2040, relative_ppl_change=100*(f["ppl"]/d["ppl"]-1),
                improved_windows=sum(y["nll"] < x["nll"] for x, y in
                                     zip(runs["direct"]["windows"], runs["fit"]["windows"])),
                advance_to_next_test=f["ppl"] < d["ppl"] and f["hits"] >= d["hits"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    print(json.dumps(compare(json.loads(p.parse_args().data.read_bytes())), indent=2))
