# SPDX-License-Identifier: AGPL-3.0-only
"""Compare equal-work gate projections by input, order and process CPU time."""
from pathlib import Path
from statistics import mean, median

PATHS = [(0, 0), (1, 768), (2, 768), (2, 896)]
PATHS += [(rows, n) for rows in (2, 4) for n in (960, 1024, 1088, 1152, 1280, 2304)]

def parse(lines):
    rows = iter(lines)
    runs = []
    for text in range(2):
        for r in range(13):
            order = range(len(PATHS))
            group = {}
            for i in order[::-1] if (r + text) % 2 else order:
                row = next(rows, "").split()
                key = ["compare", str(text), str(r), str(i)]
                if len(row) != 9 or row[:4] != key or row[8] != "0":
                    raise ValueError(key)
                wall = float(row[4])
                cpu = int(row[5]) / 1e6
                submitted, ready = map(float, row[6:8])
                if not (0 <= submitted <= ready <= wall < 190000 and 0 < cpu < 760000):
                    raise ValueError(row)
                group[i] = wall, cpu, submitted, wall - ready
            if r:
                runs.append(group)
    if next(rows, None) is not None:
        raise ValueError("unexpected record")
    return runs

def stats(values):
    return " ".join(f"{f(values):.3f}" for f in (mean, median, min, max))

if __name__ == "__main__":
    runs = parse(Path(__file__).with_name("balance.txt").read_text().splitlines())
    print("ID rows cols | wall mean median min max | CPU mean median min max | mean submit and tail")
    for i, shape in enumerate(PATHS):
        w, c, submit, tail = zip(*(r[i] for r in runs))
        print(i, *shape, stats(w), stats(c), round(mean(submit), 3), round(mean(tail), 3))
    fastest = min(range(len(PATHS)), key=lambda i: mean(r[i][0] for r in runs))
    for base in (0, 1):
        for k, label in enumerate(("wall", "cpu")):
            diff = [r[base][k] - r[fastest][k] for r in runs]
            pct = 100 * sum(diff) / sum(r[base][k] for r in runs)
            print(label, base, "-", fastest, stats(diff), f"{pct:.2f}%", sum(x > 0 for x in diff))
            print("means by input and order", *(round(mean(a), 3) for a in
                  (diff[:12], diff[12:], diff[:12:2]+diff[13::2], diff[1:12:2]+diff[12::2])))
