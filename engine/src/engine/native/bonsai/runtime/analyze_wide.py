# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import mean

def parse(lines):
    assert lines[:3]==['start wide-pairs','enter 0 joint 1','verified 0 joint 1']
    assert lines[-1]=='complete' and len(lines)==12
    data={'paired':[], 'joint':[]}
    for j,(i,m) in enumerate(((0,'paired'),(0,'joint'),(1,'joint'),(1,'paired'))):
        head=f'{i} {m} 16'
        assert lines[3+2*j]=='enter '+head
        record=lines[4+2*j].split()
        assert record[:4]==['verified',str(i),m,'16']
        p,d,a,b=[int(t)/1e9 for t in record[4:]]
        assert min(p,d,a,b)>0
        data[m].append((p,d,p+d,a,b,a+b))
    return data

if __name__=='__main__':
    data=parse(Path(__file__).with_name('wide_pairs.txt').read_text().splitlines())
    print('seconds: prefill, decode, total, CPU prefill, CPU decode, CPU total')
    for m,rows in data.items():
        avg=list(map(mean,zip(*rows)))
        for label,row in zip(('Porto','Queue','mean'),[*rows,avg]):
            print(m,label,*[round(v,5) for v in row])
        print('steps/s and busy cores',16/avg[1],avg[4]/avg[1])
    print('saved %',*[round(100*(1-mean(b)/mean(a)),4) for a,b in
                      zip(zip(*data['paired']),zip(*data['joint']))])
