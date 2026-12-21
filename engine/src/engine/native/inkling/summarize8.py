# SPDX-License-Identifier: AGPL-3.0-only
"""Run in the scratch directory with the profile8 output and captured stdout."""
import csv
import sys
from collections import Counter
from pathlib import Path


def check(ok):
    if not ok:
        raise ValueError('incomplete or inconsistent profile')


def read(path):
    with open(path) as f:
        return list(csv.reader(f))


def summarize(log):
    runs = [s.split() for s in Path(log).read_text().splitlines() if s.startswith('exact ')]
    check([(t, m) for _, t, m, *_ in runs] ==
          [('0','S'),('1','S')] + [(str(i), m) for i, order in enumerate(('WAPPA', 'WPAAP')) for m in order])
    check(all(int(n) == (6725 if m in 'PW' else 0) and min(int(w), int(c)) > 0
              for _, _, m, w, c, n in runs))
    plan = list(range(6)) + list(range(6, 18))*3 + list(range(18, 24))
    layers = [-1] + [n for n in plan for _ in range(2)] + [-1]
    result = [['text','rep','step','layer','operator','weight','format','calls','wall_ns','cpu_ns']]
    routes = [['text','visit','layer','rows','experts']]
    for t, name in enumerate(('Chart', 'Garden')):
        hist = read(f'h{t}0.csv')
        check(len(hist) == 48 and hist == read(f'h{t}1.csv'))
        for i, row in enumerate(hist):
            counts = list(map(int,row))
            check(len(counts)==129 and min(counts)>=0 and sum(counts)==128 and
                  sum(j*n for j,n in enumerate(counts))==1024)
            routes.extend([name,i,plan[i],j,n] for j,n in enumerate(counts) if n)
        reps = [(int(w),int(c)) for _,text,m,w,c,_ in runs if text==str(t) and m=='P']
        for rep, (wall,cpu) in enumerate(reps):
            calls, times, work = Counter(), Counter(), Counter()
            for step,layer,op,weight,fmt,w,c in read(f'p{t}{rep}.csv'):
                i = int(step)
                check(0<=i<98 and int(layer)==layers[i] and min(int(w),int(c))>=0)
                key = (i,layers[i],op,weight,fmt)
                calls[key]+=1
                times[key]+=int(w)
                work[key]+=int(c)
            check(sum(calls.values())==6725 and {k[0] for k in calls}==set(range(98)))
            check(sum(times.values())<=wall and sum(work.values())<=cpu)
            result.extend([name,rep,*k,n,times[k],work[k]] for k,n in calls.items())
    for file,rows in [('profile8.csv',result),('routes8.csv',routes),
                      ('runs8.csv',[['text','mode','wall_ns','cpu_ns','marks']]+[r[1:] for r in runs])]:
        with open(file,'w',newline='') as f:
            csv.writer(f,lineterminator='\n').writerows(rows)


if __name__ == '__main__':
    summarize(sys.argv[1])
