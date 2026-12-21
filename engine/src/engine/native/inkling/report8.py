# SPDX-License-Identifier: AGPL-3.0-only
"""Read the public CSV files. Times in the layer report are means in ms."""
from collections import Counter
import csv
from summarize8 import check


def rows(name):
    with open(name+'8.csv') as f:
        return list(csv.DictReader(f))


def report():
    runs,ops,hist = map(rows, ('runs','profile','routes'))
    check(len(runs)==12 and {r['text'] for r in ops}=={'Chart','Garden'})
    print('text,visit,layer,gate_format,attention_ms,ffn_ms,gate_up_ms,down_ms,total_ms,cpu_ms,rows_ge_16')
    for t,name in enumerate(('Chart','Garden')):
        measured=[r for r in runs if r['text']==str(t) and r['mode']=='P']
        check(len(measured)==2)
        totals=Counter()
        for rep,run in enumerate(measured):
            group=[r for r in ops if r['text']==name and r['rep']==str(rep)]
            check(sum(int(r['calls']) for r in group)==int(run['marks'])==6725)
            for col in ['wall_ns','cpu_ns']:
                subtotal=sum(int(r[col]) for r in group)
                check(0<subtotal<=int(run[col]))
            for r in group:
                step=int(r['step'])
                check(0<=step<=97 and int(r['calls'])>0)
                if step in (0,97):
                    continue
                i=(step-1)//2
                k=int(r['layer'])
                check(k==(i if i<6 else i-24 if i>=42 else 6+(i-6)%12))
                w=int(r['wall_ns'])/2e6
                totals[i,step%2]+=w
                totals[i,'cpu']+=int(r['cpu_ns'])/2e6
                if r['weight']=='ffn_gate_up_exps':
                    check(totals[i,'fmt'] in (0,r['format']))
                    totals[i,'fmt']=r['format']
                    totals[i,'layer']=k
                if r['weight']=='ffn_gate_up_exps' or r['operator'].startswith('gate.'):
                    totals[i,'gate']+=w
                if r['weight']=='ffn_down_exps' or r['operator'].startswith('down.'):
                    totals[i,'down']+=w
        for i in range(48):
            a,b=totals[i,1],totals[i,0]
            g,d=totals[i,'gate'],totals[i,'down']
            check(a>0 and b>=g+d and min(g,d)>0 and totals[i,'fmt'])
            h=[(int(r['rows']),int(r['experts'])) for r in hist
               if r['text']==name and int(r['visit'])==i]
            check(sum(n for j,n in h)==128 and sum(j*n for j,n in h)==1024)
            large=sum(j*n for j,n in h if j>=16)
            print(name,i,totals[i,'layer'],totals[i,'fmt'],
                  *(f'{x:.3f}' for x in (a,b,g,d,a+b,totals[i,'cpu'])),large,sep=',')


if __name__=='__main__':
    report()
