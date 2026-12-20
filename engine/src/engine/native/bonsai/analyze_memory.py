# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the paired gate log and summarize retained rounds."""
from pathlib import Path
from statistics import median, mean

def check(ok):
    if not ok:
        raise ValueError("invalid gate replay")

def parse(lines):
    rows = iter(lines)
    runs = []
    workers = []
    for t in range(2):
        for r in range(5):
            run = {}
            for mode in ("ECWRVA" if (r+t)%2 else "AVRWCE"):
                if mode in "WE":
                    for i in range(3):
                        row = next(rows).split()
                        check(row[:5] == ["memory", str(t), str(r), mode, str(i)])
                        v = list(map(int, row[5:]))
                        check(len(v) == 15 and min(v) > 0)
                        if r:
                            workers.append((mode, (r+t)%2, v))
                key, a, b, m, ms, bad = next(rows).split()
                check((key, a, b, m, bad) == ("compare", str(t), str(r), mode, "0"))
                check(0 < float(ms) < 190000)
                run[m] = float(ms)
            if r:
                runs.append(run)
    check(next(rows).split() == ["ledger", "7680", "61440"])
    check(next(rows, None) is None)
    return runs, workers

def summary(values):
    return " ".join(f"{x:.3f}" for x in (mean(values), median(values), min(values), max(values)))

if __name__ == "__main__":
    runs, workers = parse(Path(__file__).with_name("memory.txt").read_text().splitlines())
    print("mean median min max (ms)")
    for m in "AVRCWE":
        print(m, summary([x[m] for x in runs]))
    print("C-R", summary([x["C"]-x["R"] for x in runs]))
    for mode in "WE":
        group = [v for m, _, v in workers if m == mode]
        for j in (0, 5, 10):
            print(mode, j, summary([v[j]/1e6 for v in group]),
                  "mean CPU ms and events (millions)",
                  *(round(mean(v[k] for v in group)/1e6, 3) for k in range(j+1, j+5)))
        for order in range(2):
            print(mode, order, "RAM-direct", summary([(v[10]-v[0])/1e6
                  for m, o, v in workers if m == mode and o == order]))
        print(mode, "copy+RAM", summary([(v[5]+v[10])/1e6 for v in group]))
