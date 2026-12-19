# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import median
import math,sys

def analyze(lines):
    assert 'exact' in lines
    stats={}
    for n in (1,4,32):
        group=[line.split() for line in lines if line.startswith(f'shape {n} ')]
        assert ''.join(r[2] for r in group)=='CAGCAGGACGACCAG'
        result=[]
        for mode in 'CAG':
            times=[float(r[3]) for r in group if r[2]==mode]
            assert len(times)==5 and all(math.isfinite(v) and v>0 for v in times)
            result.append(median(times[1:]))
        stats[n]=result
    return stats

if __name__=='__main__':
    for n,row in analyze(Path(sys.argv[1]).read_text().splitlines()).items():
        print(n,*row)
