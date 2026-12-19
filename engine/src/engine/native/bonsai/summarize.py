# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import mean
import math,sys
def summarize(log):
    lines=log.splitlines()
    if lines[-1]!='complete':raise ValueError('incomplete')
    data=[r.split() for r in lines if r.startswith('verified ')]
    order=''.join(row[1]+row[2] for row in data)
    if order not in ('0S1S0C0H0H0C1H1C1C1H','0S1S0H1H','0S1S0C0T0T0C1T1C1C1T'):raise ValueError(order)
    out={}
    for mode in 'SCHT':
        rows=[[float(x) for x in r[3:]] for r in data if r[2]==mode]
        if not rows:continue
        assert all(len(r)==3 and all(math.isfinite(x) and x>0 for x in r) for r in rows)
        p,d,rss=map(mean,zip(*rows))
        out[mode]=[p,d,p+d,64000/p,16000/d,max(r[-1] for r in rows)/1024]
        print(mode,*[round(x,4) for x in out[mode]])
    for control in 'SC':
        if control in out:
            print('change % vs',control,*(round((x/y-1)*100,3) for x,y in zip(out.get('H',out.get('T'))[:3],out[control][:3])))
    return out
if __name__=='__main__':summarize(Path(sys.argv[1]).read_text())
