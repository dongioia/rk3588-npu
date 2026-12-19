# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from statistics import median
import math,sys
def analyze(lines):
    vals={k:[] for k in 'CGASPD'}
    assert 'exact' in lines
    for line in lines:
        if not line.startswith('timing '):continue
        _,k,v=line.split()
        assert math.isfinite(float(v)) and float(v)>0
        vals[k].append(float(v))
    for k,v in vals.items():
        assert len(v)==5
        print(k,round(median(v[1:]),5),min(v[1:]),max(v[1:]))
if __name__=='__main__':analyze(Path(sys.argv[1]).read_text().splitlines())
