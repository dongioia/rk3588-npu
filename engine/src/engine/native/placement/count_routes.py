# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from collections import Counter
import sys

def summarize(lines):
    logs=[];current=[]
    for line in lines:
        if line.startswith('route '):
            _,slot,layer,ty,*items=line.split()
            counts=list(map(int,items))
            assert len(counts)==128 and sum(counts)==1024 and all(0<=x<=128 for x in counts)
            current.append((int(layer),ty.lower(),counts))
        if line.startswith('verified '):
            assert len(current)==48
            logs.append(current)
            current=[]
    assert len(logs)==2 and not current
    allkeys=Counter()
    for prompt,rows in enumerate(logs):
        keys=Counter()
        exact=Counter()
        narrow=Counter()
        for layer,ty,counts in rows:
            if ty!='iq3_xxs':continue
            for i,n in enumerate(counts):
                if n in [48,50] and 109 in counts:exact[layer,i]+=1
                if 48<=n<=50 and max(counts)>=100:narrow[layer,i]+=1
                if 32<=n<=64 and max(counts)>=80:keys[layer,i]+=1
        print(prompt,Counter(ty for _,ty,_ in rows))
        for name,c in [('exact sizes',exact),('near',narrow),('wider',keys)]:
            print(name,sum(c.values()),len(c),max(c.values(),default=0))
        allkeys.update(keys)
    print('max reuse',max(allkeys.values(),default=0))
if __name__=='__main__':summarize(Path(sys.argv[1]).read_text().splitlines())
