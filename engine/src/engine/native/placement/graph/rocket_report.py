# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import mean
from small_report import models,check,decode


def report(root):
    rows=(root/'rocket_small.txt').read_text().splitlines()
    result=[]
    for name,(layers,k) in models.items():
        a=(root/(name+'.txt')).read_text().splitlines()
        decode(a.copy(),name)
        base=[int(x.split()[16]) for x in a if x.startswith(('stream 0 0 0 ','stream 1 0 0 '))]
        samples=[]
        for t in (0,1):
            check(rows.pop(0)==f'enter {k} {t}')
            for i in range(5):
                row=rows.pop(0).split()
                check(row[:4]==['exact',str(k),str(t),str(i)])
                wall,cpu,provider,reduce=map(int,row[4:])
                check(min(cpu,provider,reduce)>0 and wall>=provider+reduce)
                if i:
                    samples.append((wall,cpu,provider,reduce))
        wall=[x[0] for x in samples]
        result.append((name,mean(base)/(16*layers),*[mean(x)/1000 for x in zip(*samples)],min(wall)/1000,max(wall)/1000))
    check(rows==['ledger 90 4560'])
    return result


if __name__=='__main__':
    print('model,arm_pair_us,probe_us,cpu_us,provider_us,reduce_us,min_us,max_us')
    for name,*v in report(Path(__file__).parent):
        print(name,*(f'{x:.2f}' for x in v),sep=',')
