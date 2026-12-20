# SPDX-License-Identifier: AGPL-3.0-only
"""Validate matched dense gate projections and report paired differences."""
from pathlib import Path
from statistics import median, mean

def check(ok):
    if not ok:
        raise ValueError("invalid chain comparison")

def parse(lines):
    rows = iter(lines)
    runs = []
    irq = {k:[0,0,0] for k in "gh"}
    jobs = tasks = 0
    for t in range(2):
        for r in range(5):
            run = {}
            for m in ("HGhgA" if (r+t)%2 else "AghGH"):
                if m != "A":
                    row = next(rows, "").split()
                    check(len(row)==15 and row[:4]==["chain",str(t),str(r),m])
                    count, work, *v = map(int,row[4:])
                    check(count==192 and work==8*count and min(v)>=0)
                    jobs += count
                    tasks += work
                    check(sum(v[:3])==(count if m.lower()=="h" else work))
                    for i in range(3):
                        irq[m.lower()][i] += v[i]
                    if m.isupper():
                        check(min(v[3:])>0)
                        run[m+"submit"]=mean(v[3::2])/1e6
                        run[m+"wait"]=mean(v[4::2])/1e6
                    else:
                        check(sum(v[3:])==0)
                row=next(rows,"").split()
                check(len(row)==6 and row[:4]==["compare",str(t),str(r),m] and row[-1]=="0")
                run[m]=float(row[4])
                check(0<run[m]<190000)
            if r:
                runs.append(run)
    check(next(rows,"").split()==["ledger",str(jobs),str(tasks)])
    check(next(rows,None) is None)
    return runs,irq

if __name__=="__main__":
    runs,irq=parse(Path(__file__).with_name("chain.txt").read_text().splitlines())
    print("IRQ by core including warmup",irq)
    print("mean median min max (ms), negative count")
    for k in list(runs[0])+["h-g","H-G","G-g","H-h","Hsubmit-Gsubmit","Hwait-Gwait"]:
        v=[x[k] if "-" not in k else x[k.split("-")[0]]-x[k.split("-")[1]] for x in runs]
        print(k,*(round(f(v),4) for f in (mean,median,min,max)),sum(x<0 for x in v))
    for label,group in [("Porto",runs[:4]),("Queue",runs[4:]),("g first",runs[1:4:2]+runs[4:8:2]),
                        ("h first",runs[:4:2]+runs[5:8:2])]:
        print(label,"paired mean h-g",round(mean(x["h"]-x["g"] for x in group),4))
