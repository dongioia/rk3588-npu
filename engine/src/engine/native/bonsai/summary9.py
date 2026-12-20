# SPDX-License-Identifier: AGPL-3.0-only
"""Summarize the public node intervals in milliseconds per request."""
from collections import defaultdict
from statistics import mean
import csv
from analyze_ops9 import requests

def summary():
    cases=requests('ops9.txt','T')
    sums=defaultdict(lambda:defaultdict(lambda:[0,0,0,0]))
    with open('nodes9.csv') as f:
        for x in csv.DictReader(f):
            key=int(x['text']),int(x['round'])
            op=x['op'] if x['matrix']=='-' else x['matrix']
            layer=x['layer']
            for name in ('nodes',op,'layer '+layer,'matrix '+x['type0'] if x['matrix']!='-' else 'other',
                         'last down' if layer=='31' and op=='ffn_down.weight' else 'rest'):
                row=sums[name][key]
                for i,col in enumerate(('residual_ns','covered_ns','worker_cpu_ns','wall_ns')):
                    row[i]+=int(x[col])/1e6
                assert int(x['residual_ns'])+int(x['covered_ns'])==int(x['wall_ns'])
    for (t,r),(_,span,_,wall) in sums['nodes'].items():
        pre,*_,cov=cases[t,r,'T']
        assert abs(span-cov/1e6)<1e-5
        sums['outside nodes'][t,r]=[pre-wall,0,0,0]
        sums['residual'][t,r]=[pre-span,0,0,0]
    for name,runs in sorted(sums.items(),key=lambda p:-sum(x[0] for x in p[1].values())):
        assert len(runs)==8
        delta,cov,cpu,wall=zip(*runs.values())
        print(name,*(round(f,4) for f in (mean(delta),min(delta),max(delta),mean(cov),mean(cpu),mean(wall))))

if __name__=='__main__':
    summary()
