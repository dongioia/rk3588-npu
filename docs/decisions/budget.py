# SPDX-License-Identifier: AGPL-3.0-only
"""Estimate the scope of a decode change from the T5.46 public log."""
from collections import defaultdict
from pathlib import Path
from statistics import mean

log = Path(__file__).resolve().parents[2]/'engine/src/engine/native/placement/graph/stream_runs.txt'


def extract(lines):
    runs = defaultdict(dict)
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        if fields[0]=='run':
            name = ' '.join(fields[2:])
        if fields[0]=='stream':
            text,mode,rnd,*values = map(int, fields[1:])
            if mode not in (0,2):
                continue
            key = text,mode,rnd
            if len(values)!=19 or key in runs[name] or min(values[0:2])<=0:
                raise ValueError(line)
            runs[name][key]=values
    return runs


def summary(data):
    for name,runs in data.items():
        modes = {m for _,m,_ in runs}
        if modes=={0} and name=='Gemma 3 (park)':
            continue
        rounds = 4 if name=='Gemma 3' else 3
        if set(runs)!={(t,m,r) for t in (0,1) for m in (0,2) for r in range(rounds+1)}:
            raise ValueError(name)
        groups = [5] if name.startswith('Inkling') else [1,2]
        base,delta,request,steps,observed = [],[],[],[],[]
        for t in (0,1):
            a,b = (runs[t,m,0] for m in (0,2))
            if any(row[:2]!=a[:2] for key,row in runs.items() if key[0]==t):
                raise ValueError('work changed')
            # First eleven fields cover input through RSS. The remaining eight are us.
            cost = lambda x: sum(x[11+i] for i in groups)/1000
            base.append(cost(a))
            delta.append((cost(b)-cost(a))/a[1])
            steps.append(a[1])
            for r in range(1,rounds+1):
                request.append(runs[t,0,r][6]/1e6)
                observed.append((runs[t,2,r][5]-runs[t,0,r][5])/1e6/a[1])
        share = mean(base)/mean(request)
        if not 0<share<1:
            raise ValueError('units')
        yield [name,mean(base)/mean(steps),100*share,100*share/5,
               0.05*mean(request)/mean(steps),mean(delta),mean(observed)]


if __name__=='__main__':
    print('model,group_ms_step,share_pct,save_pct_at_1.25x,need_ms_step_for_5pct,group_delta_ms_step,decode_delta_ms_step')
    for name,*v in summary(extract(log.read_text().splitlines())):
        print(name,*(f'{x:.3f}' for x in v),sep=',')
