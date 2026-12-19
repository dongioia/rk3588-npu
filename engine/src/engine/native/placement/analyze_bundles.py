# SPDX-License-Identifier: AGPL-3.0-only
"""Replay the private run's timing and submission records without model weights."""
from pathlib import Path
from statistics import median
import math
import sys

def read(lines):
    order = [(str(i), m) for i in range(13) for m in ('TBGRA' if i%2 else 'ARGBT')]
    calls = {'A': 0, 'R': 72, 'G': 9, 'B': 9, 'T': 3}
    jobs = 3*sum(calls[m] for _,m in order)
    tasks = 3*72*sum(m!='A' for _,m in order)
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
    base=values['R']
    for m,v in values.items():
        ratios=[x/y for x,y in zip(v,base)]
        print(m,3*calls[m],*[round(x,4) for x in (min(v),median(v),max(v),100*(1-median(ratios)))],
              sum(x<1 for x in ratios))
    return values

if __name__=='__main__':
    read(Path(sys.argv[1]).read_text().splitlines())
