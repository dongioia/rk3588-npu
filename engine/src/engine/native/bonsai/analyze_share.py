# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the resident column split and summarize paired measurements."""
from pathlib import Path
from statistics import mean, median

ORDER = "AVDCRSPX"

def check(valid):
    if not valid:
        raise ValueError("invalid column split record")

def parse(lines):
    rows = iter(lines)
    runs, irq = [], [0, 0, 0]
    jobs = tasks = 0
    for text in range(2):
        for r in range(5):
            run = {}
            for mode in ORDER[::-1] if (r + text) % 2 else ORDER:
                key = [str(text), str(r), mode]
                if mode in "RSPX":
                    row = next(rows, "").split()
                    check(len(row) == 15 and row[:4] == ["chain"] + key)
                    count, work, *v = map(int, row[4:])
                    check(count == 192 and work == 1536)
                    check(min(v) >= 0 and sum(v[:3]) == count and not any(v[3:]))
                    jobs += count
                    tasks += work
                    irq = [a + b for a, b in zip(irq, v)]
                row = next(rows, "").split()
                check(len(row) == 7 and row[:4] == ["compare"] + key and row[5] == "0")
                wall, cpu = float(row[4]), int(row[6]) / 1e6
                check(0 < wall < 190000 and 0 < cpu < 760000)
                run[mode] = wall, cpu
            if r:
                runs.append(run)
    check(next(rows, "").split() == ["ledger", str(jobs), str(tasks)])
    check(next(rows, None) is None)
    return runs, irq

def summary(v):
    return " ".join(f"{f(v):.3f}" for f in (mean, median, min, max))

if __name__ == "__main__":
    runs, irq = parse(Path(__file__).with_name("share.txt").read_text().splitlines())
    print("IRQ counts", irq)
    for k, label in enumerate(("wall", "process CPU")):
        print(label, "ms, mean median min max")
        for mode in ORDER:
            print(mode, summary([r[mode][k] for r in runs]))
        for a, b in ("VD", "AC", "AD", "SP", "RP", "RX", "DX", "CX"):
            diff = [r[a][k] - r[b][k] for r in runs]
            pct = 100 * sum(diff) / sum(r[a][k] for r in runs)
            print(a, "-", b, summary(diff), f"{pct:.2f}%", sum(x > 0 for x in diff))
