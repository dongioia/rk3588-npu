# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the paired 9B run with and without repeated Vulkan weight copies."""
from math import isfinite
from pathlib import Path
from statistics import mean
from analyze_graph9 import FIELDS, check, stats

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
            for mode in "RH" if (r+text)%2 else "HR":
                check(take("enter", 4) == [str(text), str(r), mode], "order")
                check(take("copies", 2) == [str(62*6144*64*5*4 if mode=="H" else 0)], "bytes")
                t, m, pre, dec, rss, j, cp, cd = take("verified", 9)
                check((t, m, j) == (str(text), mode, str(r)), "verification")
                p, d, a, b = float(pre)/1000, float(dec)/1000, int(cp)/1e9, int(cd)/1e9
                check(all(isfinite(x) and x > 0 for x in (p, d, a, b)), "clocks")
                check(a <= 4.01*p and b <= 4.01*d, "four A76 cores")
                check(int(rss) >= peak and int(rss) > 0, "RSS")
                peak = int(rss)
                run[m] = (p, d, p+d, a, b, a+b)
            if r:
                runs.append(run)
    check(take("final", 4) == [count, size, pack], "stable panels")
    width, length, host, mapped = take("banks", 5)
    check((width, length) == ("6144","62") and 0 < float(host) < 1e6 and
          0 < float(mapped) < 1e6, "weight banks")
    check(take("complete", 1) == [] and next(rows, None) is None, "completion")
    return runs, peak

if __name__ == "__main__":
    runs, peak = parse(Path(__file__).with_name("resident9.txt").read_text().splitlines())
    print("peak KiB", peak)
    for k, label in enumerate(FIELDS):
        h, r = ([v[m][k] for v in runs] for m in "HR")
        diff = [a-b for a,b in zip(h,r)]
        print(label, "mean median min max (s)")
        print("H", stats(h), "R", stats(r))
        print("H-R", stats(diff), f"{100*sum(diff)/sum(h):.3f}%", sum(x>0 for x in diff))
        print("mean savings per input",mean(diff[:2]),mean(diff[2:]))
