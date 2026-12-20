# SPDX-License-Identifier: AGPL-3.0-only
"""Check coverage and summarize forward wall and process CPU time in seconds."""
from pathlib import Path
from statistics import mean, median
from math import isfinite

MODES = "SPGHM"
FIELDS = ("prefill", "decode", "total", "cpu_pre", "cpu_decode", "cpu_total")

def check(valid, label):
    if not valid:
        raise ValueError(label)

def parse(lines):
    rows = iter(lines)
    def take(name, size):
        row = next(rows, "").split()
        check(len(row) == size and row[0] == name, name)
        return row[1:]

    check(take("arch", 2) == ["qwen35"], "arch")
    check(take("type", 3) == ["f32", "225"], "float count")
    check(take("type", 3) == ["q2_0", "202"], "Q2 count")
    opened, nv, layers = take("open", 4)
    check(float(opened) > 0 and (nv, layers) == ("248320", "32"), "model")
    count, size, pack, cold = take("panels", 5)
    check((count, size) == ("201", "2230124544") and 0 < float(pack) < float(cold), "panels")
    runs, peak = [], 0
    for text in range(2):
        for r in range(3):
            run = {}
            for mode in MODES[::-1] if (text+r) % 2 else MODES:
                check(take("enter", 4) == [str(text), str(r), mode], "order")
                t, m, pre, dec, rss, j, cp, cd = take("verified", 9)
                check((t, m, j) == (str(text), mode, str(r)), "verification")
                p, d, a, b = float(pre)/1000, float(dec)/1000, int(cp)/1e9, int(cd)/1e9
                check(all(isfinite(x) and x > 0 for x in (p, d, a, b)), "clocks")
                check(a <= 4.01*p and b <= 4.01*d, "four A76 cores")
                check(int(rss) >= peak > -1 and int(rss) > 0, "peak RSS")
                peak = int(rss)
                run[m] = (p, d, p+d, a, b, a+b)
            if r:
                runs.append(run)
    check(take("final", 4) == [count, size, pack], "stable panels")
    for n in (4096, 6144, 12288):
        cols, matrices, ms = take("bank", 4)
        check((int(cols), int(matrices)) == (n, 62) and 0 < float(ms) < 1e6, "bank")
    check(take("complete", 1) == [] and next(rows, None) is None, "completion")
    return runs, peak

def stats(values):
    return " ".join(f"{f(values):.4f}" for f in (mean, median, min, max))

if __name__ == "__main__":
    runs, peak = parse(Path(__file__).with_name("graph9-share.txt").read_text().splitlines())
    print("peak KiB", peak)
    for m in MODES:
        for label, values in zip(FIELDS, zip(*(r[m] for r in runs))):
            print(m, label, stats(values))
    for base, new in ("SH", "PH", "GH", "PM", "HM"):
        for i, label in enumerate(FIELDS):
            diff = [r[base][i]-r[new][i] for r in runs]
            pct = 100 * sum(diff) / sum(r[base][i] for r in runs)
            print(base, "-", new, label, stats(diff), f"{pct:.2f}%", sum(x>0 for x in diff))
