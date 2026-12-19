# SPDX-License-Identifier: AGPL-3.0-only
from collections import Counter,defaultdict
from statistics import mean
import sys
def analyze(lines):
    times=defaultdict(list); nodes=defaultdict(list); calls=Counter()
    lines=[x.strip() for x in lines]
    phases=[i for i,x in enumerate(lines) if x.startswith('phase ')]
    order=''.join(lines[i].split()[1] for i in phases)
    assert order in ('11AA12BB2','1AA12BB2')
    if order=='11AA12BB2': lines=lines[phases[1]:]
    for line in lines:
        r=line.split()
        if not r:continue
        if r[0]=='phase':
            phase=r[1];last=0
        elif r[0]=='node':
            token,layer,kind,ty,start,end,release=map(int,r[1:])
            assert phase in 'AB' and 0<=layer<24 and kind in (1,2) and last<=start<=end<=release
            last=release
            nodes[phase,kind,ty].append((end-start,release-end))
            calls[phase,token,kind]+=1
        elif r[0]=='jobs':
            assert int(r[1])==(288 if phase in 'B2' else 0)
        elif r[0] in ('1','2'):
            assert r[0]==('1' if phase in '1A' else '2')
            times[phase].append(float(r[2]))
    for off,on in [('1','A'),('2','B')]:
        assert len(times[off])==len(times[on])==2
        for t in range(1,13):
            for k in [1,2]: assert calls[on,t,k]==96
        print(on,'mean off/on and delta %',mean(times[off]),mean(times[on]),round(100*(mean(times[on])/mean(times[off])-1),3))
    for key,v in sorted(nodes.items()):
        print(key,len(v),*(round(sum(x)/24e6,4) for x in zip(*v)))
if __name__=='__main__':analyze(open(sys.argv[1]))
