# SPDX-License-Identifier: AGPL-3.0-only
"""Replay the private run's timing and submission records without model weights."""
from pathlib import Path
from statistics import median
import math
import sys

def read(lines):
    order = [(str(i), m) for i in range(13) for m in ('LSDBA' if i%2 else 'ABDSL')]
    calls = {'A': 0, 'B': 9, 'D': 9, 'S': 3, 'L': 1}
    jobs = 3*sum(calls[m] for _,m in order)
    tasks = 3*sum(0 if m=='A' else 72 if m=='B' else 18 for _,m in order)
    if len(lines)!=len(order)+1 or lines[-1]!=f'ledger {jobs} {tasks}':
        raise ValueError('incomplete run or unexpected ledger')
    values = {m:[] for m in calls}
    for (i,m),line in zip(order, lines[:-1]):
        label,number,mode,t = line.split()
        ms = float(t)
        if (label,number,mode)!=('match',i,m) or not math.isfinite(ms) or ms<=0:
            raise ValueError('bad timing or order')
        if i!='0':
            values[m].append(ms)
    base=values['B']
    for m,v in values.items():
        ratios=[x/y for x,y in zip(v,base)]
        print(m,3*calls[m],*[round(x,4) for x in (min(v),median(v),max(v),100*(1-median(ratios)))],
              sum(x<1 for x in ratios))
    return values

if __name__=='__main__':
    read(Path(sys.argv[1]).read_text().splitlines())
