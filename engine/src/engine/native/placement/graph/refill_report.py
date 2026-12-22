# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import mean,median
from traffic_report import models,check,decode,summarize


def collect(lines,name):
    clean=[]
    counts={}
    for line in lines:
        if not line.startswith('refill '):
            clean.append(line)
            continue
        _,t,m,r,l1,l2=line.split()
        check(clean[-1]==f'enter {t} {m} {r}')
        key=int(t),int(m),int(r)
        check(key not in counts and min(int(l1),int(l2))>0)
        counts[key]=(int(l1),int(l2))
    data,_,_=decode(clean,name)
    check(counts.keys()==data.keys())
    return data,counts


def stats(counts,m,k):
    pairs=[(counts[t,m,r][k],counts[t,0,r][k]) for t in range(2) for r in range(1,4)]
    delta=[100*(a/b-1) for a,b in pairs]
    return [mean(a for a,b in pairs)/16,median(delta),min(delta),max(delta),sum(x<0 for x in delta)]


if __name__=='__main__':
    root=Path(__file__).parent
    print('model,mode,pre_s,in_rate,decode_s,out_rate,request_s,cpu_ms_step,cpu_pct,request_cpu_s,delta_pct,min_pct,max_pct,cpu_delta_pct,wins,l1_step,l1_pct,l1_min,l1_max,l1_wins,l2_step,l2_pct,l2_min,l2_max,l2_wins')
    for name in models:
        data,counts=collect((root/(name+'.pmu.txt')).read_text().splitlines(),name)
        for m in range(4):
            row=summarize(data,m)+stats(counts,m,0)+stats(counts,m,1)
            print(name,m,*(f'{v:.4f}' for v in row),sep=',')
