# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import mean, median
import math

def analyze(data):
    lines=iter(data.splitlines())
    times={m:[] for m in 'AVR'}
    samples=[]
    for text in range(2):
        for r in range(5):
            for m in ('RVA' if r%2 else 'AVR'):
                row=next(lines).split()
                if len(row)!=6 or row[:4]!=['compare',str(text),str(r),m] or row[-1]!='0':
                    raise ValueError('order or output mismatch')
                ms=float(row[4])
                if not math.isfinite(ms) or ms<=0:
                    raise ValueError('duration')
                if r:
                    times[m].append(ms)
                if m!='R':
                    continue
                row=next(lines).split()
                if len(row)!=23 or row[:3]!=['phase',str(text),str(r)]:
                    raise ValueError('missing profile')
                a=list(map(int,row[3:]))
                if min(a)<0 or sum(a[:6])!=a[8] or sum(a[-3:])!=64 or not 0<a[8]<=ms*1e6+500:
                    raise ValueError('invalid totals')
                if any(a[i]>a[i+8] for i in range(1,5)) or a[6]>a[16] or a[7]>a[14]:
                    raise ValueError('worker totals')
                if r:
                    samples.append([x/1e6 for x in a[:17]]+[ms-a[8]/1e6])
    if list(lines)!=['ledger 1920 15360']:
        raise ValueError('ledger')
    return times,samples

if __name__=='__main__':
    times,samples=analyze(Path(__file__).with_name('phase.txt').read_text())
    for name,x in times.items():
        print(name,'median, mean, min, max (ms)',median(x),mean(x),min(x),max(x))
    print('Time in ms, share of projection (%), minimum and maximum in ms')
    for label,x in zip('before submit wait checks reduce tail cpu_reduce cpu_wait inside sum_submit sum_wait sum_checks sum_reduce cpu_sum_submit cpu_sum_wait cpu_sum_checks cpu_sum_reduce outside'.split(),zip(*samples)):
        share='-' if 'sum_' in label or label.startswith('cpu_') else round(100*mean(x)/mean(times['R']),3)
        print(label,round(mean(x),4),share,round(min(x),4),round(max(x),4))
