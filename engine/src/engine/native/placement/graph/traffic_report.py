# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import mean
from small_report import check,models,summarize

widths={'smol135':1536,'smol360':2560,'qwen05':4864}

def decode(rows,name):
    layers,k=models[name]
    total=3*layers*k*widths[name]//256
    seq=[(t,m,0) for t in (0,1) for m in range(4)]+[(0,4,0),(1,5,0)]
    seq+=[(t,(r-1+(3-j if t else j))%4,r) for r in range(1,4) for t in (0,1) for j in range(4)]
    check(len(rows)==4*len(seq)+2)
    data={}
    escapes=None
    for t,m,r in seq:
        key=t,m,r
        check(rows.pop(0)==f'enter {t} {m} {r}')
        tag,*values=rows.pop(0).split()
        banks,groups,exc,refused=map(int,values)
        ready=bool(t or r or m>=2)
        check(tag=='payload' and banks==12*layers*ready and groups==total*ready)
        check(refused==12*16*layers*(m==4) and 0<=exc<=groups)
        if ready:
            if escapes is None:escapes=exc
            check(exc==escapes)
        check(rows.pop(0)==f'tiles {t} {m} {r} {48*layers*(m in (2,3))}')
        tag,*values=rows.pop(0).split()
        i,mode,rep,n,s,j,u,p,d,w,cp,cd,cw,rss,*profile=map(int,values)
        check(tag=='stream' and (i,mode,rep)==key and len(profile)==8)
        check(n>0 and s==16 and w>=p+d and cw>=cp+cd and min(p,d,cp,cd)>0)
        check(j==s*layers*(m==1) and u==0)
        data[key]=(p/1e9,d/1e9,w/1e9,cp/1e9,cd/1e9,cw/1e9,n,s,rss)
        check(n==data[t,0,0][6])
    check(rows==['identity','complete'])
    return data,total,escapes

if __name__=='__main__':
    root=Path(__file__).parent
    print('model,mode,pre_s,in_rate,decode_s,out_rate,request_s,cpu_ms_step,cpu_pct,request_cpu_s,delta_pct,min_pct,max_pct,cpu_delta_pct,wins,groups,escapes,logical_bytes,peak_kib')
    for name in models:
        data,groups,esc=decode((root/(name+'.traffic.txt')).read_text().splitlines(),name)
        for m in range(4):
            size=groups*272 if m!=3 else groups*270+16*esc
            print(name,m,*(f'{v:.4f}' for v in summarize(data,m)),groups,esc,size,max(v[-1] for v in data.values()),sep=',')
