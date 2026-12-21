# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import mean,median
from math import ceil


def check(ok):
    if not ok:
        raise ValueError("invalid single-token log")


def read(path,count,order,gate=17,rotate=False):
    lines=Path(path).read_text().splitlines()
    runs={}
    second=order[len(order)//2:]+order[:len(order)//2] if rotate else order[::-1]
    for text in range(2):
        check(lines.pop(0)==f'enter {text} prefill')
        for r,code in enumerate('01230'+(second if text else order)):
            mode=int(code)
            n=4 if r<5 else count
            check(lines.pop(0)==f'enter {text} {r} {mode} {n}')
            tag,t,index,m,size,w,c,ffn,g,d,*steps=lines.pop(0).split()
            check([tag,t,index,m,size]==['exact',str(text),str(r),code,str(n)])
            check(int(g)==(gate*n if mode&1 else 0) and int(d)==(44*n if mode&2 else 0))
            steps=list(map(int,steps))
            check(len(steps)==n and min(steps)>0 and sum(steps)==int(w))
            check(0<float(ffn)*1e9<int(w) and 0<int(c)<int(w)*4.1)
            if r>=5:
                runs.setdefault((text,mode),[]).append((int(w)/n/1e6,int(c)/n/1e6,float(ffn)*1000/n,steps))
    check(lines==['complete'])
    return runs


def report(runs):
    print('text mode ms/step steps/s CPU-ms/step CPU% FFN-ms p95-ms min-mean max-mean paired-wall% paired-CPU%')
    for (t,m),records in sorted(runs.items()):
        base=runs[t,0]
        check(len(base)==len(records))
        wall,cpu,ffn=(mean(r[i] for r in records) for i in range(3))
        steps=sorted(x for r in records for x in r[3])
        paired=[100*median(a[i]/b[i]-1 for a,b in zip(records,base)) for i in (0,1)]
        print(('Porto','Queue')[t],m,*(f'{x:.3f}' for x in (
            wall,1000/wall,cpu,100*cpu/wall,ffn,steps[ceil(.95*len(steps))-1]/1e6,
            min(a[0] for a in records),max(a[0] for a in records),*paired)))


def archive(directory):
    for i in range(1,5):
        print('Pilot',i)
        report(read(directory/f'p{i}.txt',8,'01233210',46 if i==4 else 17))
    print('Sustained')
    runs=read(directory/'long.txt',96,'01233210',46,True)
    report(runs)
    for m in (1,2,3):
        pairs=[(b,a) for t in (0,1) for b,a in zip(runs[t,0],runs[t,m])]
        print('mode',m,'of',len(pairs),'pairs')
        for label,i in [('wall',0),('cpu',1),('ffn',2)]:
            v=[100*(a[i]/b[i]-1) for b,a in pairs]
            print(label,'wins',sum(x<0 for x in v),'median, min, max %',
                  *(f'{x:.3f}' for x in (median(v),min(v),max(v))))
        print('rate median %',f'{median(100*(b[0]/a[0]-1) for b,a in pairs):.3f}')


if __name__=='__main__':
    archive(Path(__file__).resolve().parent/'token_runs')
