# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import median,mean
import sys

models={'smol135':(30,576),'smol360':(32,960),'qwen05':(24,896)}
modes=[0,1,2,7,3,6,8]


def check(ok):
    if not ok:
        raise ValueError('incomplete or inconsistent run')


def decode(rows,name):
    pairs,k=models[name]
    seq=[(t,m,0) for t in (0,1) for m in modes]+[(0,4,0),(1,5,0)]
    seq+=[(t,modes[(r-1+(6-j if t else j))%7],r)
          for r in range(1,4) for t in (0,1) for j in range(7)]
    data={}
    for t,m,r in seq:
        key=(t,m,r)
        check(rows.pop(0)==f'enter {t} {m} {r}')
        tile=rows.pop(0).split()
        check(tile[:4]==['tiles',str(t),str(m),str(r)] and (int(tile[4])>0)==(m==2))
        tag,*values=rows.pop(0).split()
        i,mode,rep,n,s,j,u,p,d,w,cp,cd,cw,rss,*profile=map(int,values)
        check(tag=='stream' and (i,mode,rep)==key and len(profile)==8)
        check(n>0 and s==16 and w>=p+d and cw>=cp+cd and min(p,d,cp,cd)>0)
        check(j==(s*pairs if m in (1,7,3,6,8) else int(m==4)))
        check(u==(pairs*(2 if m==7 else int(m in (3,8))) if not t and not r else 0))
        data[key]=(p/1e9,d/1e9,w/1e9,cp/1e9,cd/1e9,cw/1e9,n,s,rss)
        check(n==data[t,0,0][6])
    check(rows==['identity','complete'])
    return data


def summarize(data,mode):
    a=[data[t,mode,r] for t in (0,1) for r in range(1,4)]
    b=[data[t,0,r] for t in (0,1) for r in range(1,4)]
    p,d,w,cp,cd,cw,n,s,rss=map(mean,zip(*a))
    dt=[100*(x[1]/y[1]-1) for x,y in zip(a,b)]
    ct=[100*(x[4]/y[4]-1) for x,y in zip(a,b)]
    return [p,n/p,d,s/d,w,cd*1000/s,100*cd/d,cw,median(dt),min(dt),max(dt),median(ct),sum(v<0 for v in dt)]


if __name__=='__main__':
    root=Path(__file__).parent
    print('model,mode,pre_s,in_rate,decode_s,out_rate,request_s,cpu_ms_step,cpu_pct,request_cpu_s,delta_pct,min_pct,max_pct,cpu_delta_pct,wins')
    for name in models:
        data=decode((root/(name+'.txt')).read_text().splitlines(),name)
        for m in modes:
            print(name,m,*(f'{v:.4f}' for v in summarize(data,m)),sep=',')
