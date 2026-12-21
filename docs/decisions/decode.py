# SPDX-License-Identifier: AGPL-3.0-only
"""Recompute single-stream targets from the archived ARM controls."""
import json
from statistics import mean
from budget import extract, log, summary


def target(ms, group):
    # A 10% higher rate means dividing elapsed time by 1.1.
    saving = ms/11
    if not 0 < saving < group <= ms:
        raise ValueError('check region and time units')
    return [ms,1000/ms,group,100*group/ms,saving,group/(group-saving)]


def report():
    runs=extract(log.read_text().splitlines())
    for name,group,*_ in summary(runs):
        timed=[v for (_,mode,r),v in runs[name].items() if mode==0 and r>0]
        steps=sum(v[1] for v in timed)
        ms=sum(v[5] for v in timed)/1e6/steps
        cpu=sum(v[8] for v in timed)/1e6/steps
        yield [name,*target(ms,group),cpu]
    joint=json.loads((log.parents[2]/'inkling/joint_results.json').read_text())
    for text in ('porto','queue'):
        data=[r for r in joint[text+'_96'] if r['mode']==1]
        if len(data)!=2 or any(r['gpu_jobs'] for r in data):
            raise ValueError(text)
        yield ['Inkling '+text,*target(mean(r['ms'] for r in data),
                                      mean(r['moe'] for r in data)),None]


if __name__=='__main__':
    print('model,ms_step,steps_s,region_ms,region_pct,save_ms_for_10pct_rate,region_speedup_needed,cpu_ms_step')
    for name,*v in report():
        print(name,*('NA' if x is None else f'{x:.3f}' for x in v),sep=',')
