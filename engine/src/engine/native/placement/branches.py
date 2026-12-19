# SPDX-License-Identifier: AGPL-3.0-only
"""Replay host branch timings. Never assume that host intervals are device timestamps."""
import sys,json,statistics,math
from statistics import median
def costs(rows):
    for mode in 'SP':
        group=[r for r in rows if r['mode']==mode]
        assert len(group)==4
        durations=[];delay=[];cuts=[]
        for r in group:
            iv=r['branch_intervals_ms']
            assert len(iv)==3 and all(0<=a<b<=r['ms']+.01 for a,b in iv)
            durations.append([b-a for a,b in iv])
            start,end=r['vulkan_wait_ms']
            a,b=iv[1]
            assert a<=start<=end<=b
            delay.append(end-start)
            # Fixed starts. Removing the host wait advances only the GPU branch.
            if mode=='P':
                assert all(x<y for x,y in iv)
                cuts.append(max(v for _,v in iv)-max(iv[0][1],b-(end-start),iv[2][1]))
        print(mode,'wall, branch spans, Vulkan wait, parallel join saving',*(round(x,3) for x in [median(r['ms'] for r in group),*map(median,zip(*durations)),median(delay)]),round(median(cuts),3) if cuts else '-')
if __name__=='__main__':
    data=json.load(open(sys.argv[1]))
    for k in ['vector_host','three_device']:
        print(k)
        assert data[k]['rounds'][0]['mode']=='S'
        costs(data[k]['rounds'][1:])
