# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import mean, median

def parse(lines):
    rows = iter(lines)
    data = []
    for t in range(2):
        for r in range(5):
            run = {}
            for mode in ("3210A" if (t+r)%2 else "A0123"):
                key, a, b, m, ms, bad = next(rows).split()
                if (key,a,b,m,bad) != ("compare",str(t),str(r),mode,"0") or not 0<float(ms)<190000:
                    raise ValueError("unexpected projection")
                run[m] = float(ms)
            if r:
                data.append(run)
    if next(rows,None) is not None:
        raise ValueError("unexpected extra data")
    return data

if __name__ == "__main__":
    runs = parse(Path(__file__).with_name("groups.txt").read_text().splitlines())
    print("mean median min max (ms)")
    for k in ["A","0","1","2","3","0-1","2-1","3-1"]:
        v = [x[k[0]]-x[k[2]] if "-" in k else x[k] for x in runs]
        print(k, *(round(f(v),3) for f in (mean,median,min,max)))
