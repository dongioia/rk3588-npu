# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import median, mean

def check(ok):
    if not ok:
        raise ValueError("invalid lane test")

def parse(lines):
    rows = iter(lines)
    runs = []
    for t in range(2):
        for r in range(5):
            run = {}
            for mode in ("tlrTLRVA" if (r+t)%2 else "AVRLTrlt"):
                if mode in "RLT":
                    row = next(rows).split()
                    check(row[:4] == ["lanes", str(t), str(r), mode])
                    v = list(map(int, row[4:]))
                    check(len(v) == 6 and min(v) > 0)
                    run[mode+"wall"] = mean(v[::2])/1e6
                    run[mode+"cpu"] = mean(v[1::2])/1e6
                key, a, b, m, ms, bad = next(rows).split()
                check((key, a, b, m, bad) == ("compare", str(t), str(r), mode, "0"))
                check(0 < float(ms) < 190000)
                run[m] = float(ms)
            if r:
                runs.append(run)
    check(next(rows).split() == ["ledger", "11520", "92160"])
    check(next(rows, None) is None)
    return runs

if __name__ == "__main__":
    runs = parse(Path(__file__).with_name("lanes.txt").read_text().splitlines())
    print("mean median min max (ms)")
    for k in list(runs[0])+["l-r", "t-l", "t-r", "R-r", "L-l", "T-t"]:
        v = [x[k[0]]-x[k[2]] if "-" in k else x[k] for x in runs]
        print(k, *(round(f(v), 3) for f in (mean, median, min, max)))
