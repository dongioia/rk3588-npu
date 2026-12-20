# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the full-graph length experiment. Times below are milliseconds."""
from math import isfinite
from pathlib import Path
from statistics import mean, median

TEXTS = ("porto", "queue", "garden", "chart")
LENGTHS = (64, 32, 128)
PHASES = ("copy", "copy_cpu", "submit", "suffix", "wait", "output", "barrier", "covered")
FIELDS = ("prefill", "decode", "total", "cpu_pre", "cpu_decode", "cpu_total")

def check(valid, msg):
    if not valid:
        raise ValueError(msg)

def cases():
    for t, name in enumerate(TEXTS):
        for j in range(3):
            yield t*3+j, name, LENGTHS[(t+j)%3]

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
    runs, peak = [], 0
    for i, name, length in cases():
        check(take("input", 4) == [str(i), name+".txt", str(length)], "input")
        if i == 0:
            count, size, pack, cold = take("panels", 5)
            check((count, size) == ("201", "2230124544") and 0 < float(pack) < float(cold), "panels")
        for r in range(3):
            run = {"text":name, "n":length, "round":r}
            for m in "RH" if (r+i)%2 else "HR":
                check(take("enter", 4) == [str(i), str(r), m], "order")
                ns = list(map(int, take("profile", 9)))
                check(min(ns)>=0 and min(ns[2:6])>0, "phase clock")
                check(sum(ns)-ns[1]-ns[-1] <= ns[-1], "overlap")
                check((min(ns[:2])>0 if m=="H" else ns[:2]==[0,0]), "copy clock")
                check(take("copies", 2) == [str(62*6144*64*5*4 if m=="H" else 0)], "bytes")
                t, path, pre, dec, rss, j, cp, cd = take("verified", 9)
                check((t, path, j) == (str(i), m, str(r)), "verification")
                p, d, a, b = float(pre), float(dec), int(cp)/1e6, int(cd)/1e6
                check(all(isfinite(x) and x > 0 for x in (p, d, a, b)), "clocks")
                check(a<=4.01*p and b<=4.01*d and ns[-1]/1e6<p and ns[1]/1e6<a, "clock bounds")
                check(int(rss)>=peak and int(rss)>0, "RSS")
                peak = int(rss)
                run[m] = dict(zip(FIELDS,(p,d,p+d,a,b,a+b)))
                run[m].update(zip(PHASES,(x/1e6 for x in ns)))
                run[m]["other"] = p - ns[-1]/1e6
            if r:
                runs.append(run)
    check(take("final", 4) == [count, size, pack], "stable panels")
    width, length, host, mapped = take("banks", 5)
    check((width, length) == ("6144","62") and 0<float(host)<1e6 and 0<float(mapped)<1e6, "banks")
    check(take("complete", 1) == [] and next(rows, None) is None, "completion")
    return runs, peak

def report(runs):
    for n in sorted(LENGTHS):
        pairs = [r for r in runs if r["n"]==n]
        print(n, "tokens, ms, means H R, paired H-R mean median min max percent wins")
        for k in FIELDS + PHASES + ("other",):
            h,r = ([v[m][k] for v in pairs] for m in "HR")
            diff = [a-b for a,b in zip(h,r)]
            pct = 100*sum(diff)/sum(h) if sum(h) else 0
            print(k, *(f"{v:.3f}" for v in (mean(h),mean(r),mean(diff),median(diff),
                                            min(diff),max(diff),pct)),sum(x>0 for x in diff))
        for name in TEXTS:
            by_text = [r for r in pairs if r["text"]==name]
            print(name, *(round(mean(r["H"][k]-r["R"][k] for r in by_text),3)
                          for k in ("prefill","total","cpu_total")))

if __name__ == "__main__":
    runs, peak = parse(Path(__file__).with_name("lengths.txt").read_text().splitlines())
    print("peak KiB", peak)
    report(runs)
