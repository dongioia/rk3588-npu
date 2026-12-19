# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import json,statistics as st,sys,math
def replay(lines,ink):
    base=[];rows=[]
    for l in lines:
        r=l.split()
        if r and r[0] in ('C','D','F'):
            assert 0<float(r[3])<=float(r[4])<float(r[5])
            if r[0]=='C':base.append(float(r[5]))
            else:rows.append([r[0],int(r[1]),float(r[5])])
    profiles=[l.split() for l in lines if l.startswith(('profile D ','profile F '))]
    if len(base)!=4 or len(profiles)!=len(rows) or len(rows)!=8:raise ValueError('incomplete')
    for r,p in zip(rows,profiles):
        assert r[0]==p[1] and len(p)==15
        t=list(map(float,p[5:]))
        assert t[5]==3*(6+2*r[1]) and 0<=t[8]<=t[7] and all(math.isfinite(x) and x>=0 for x in t)
        r.extend([t[7],t[8],r[2]-t[8]])
    assert len(ink)==8
    for m in 'DF':
        a=[r for r in rows if r[0]==m]
        assert sorted(r[1] for r in a)==[0,0,1,1]
        print(m,'total/provider/wait/without wait/ms above target',*[round(st.mean(x),3) for x in zip(*(r[2:] for r in a))],round(st.mean(r[-1] for r in a)-.95*st.mean(base),3))
    for m in '123':
        a=[r for r in ink if r[0]==m]
        assert len(a)==2
        total,att,moe,head=[st.mean(float(r[i]) for r in a) for i in [2,4,5,6]]
        print(m,'total/attention/moe/head/residual',*[round(v,3) for v in (total,att,moe,head,total-att-moe-head)])
if __name__=='__main__':
    data=json.loads(Path(sys.argv[1]).read_text())
    replay(data['lxask'],data['inkling'])
