# SPDX-License-Identifier: AGPL-3.0-only
"""Match the dense gate trace and print aggregate timing data as JSON."""
import bisect
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from analyze_chain import parse

if not __debug__:
    raise RuntimeError('Run with assertions enabled')

d = Path(sys.argv[1] if len(sys.argv) > 1 else 'dense-run')
core = {'fdab0000.npu': 0, 'fdac0000.npu': 1, 'fdad0000.npu': 2}
q = {}
run = {}
done = {}
fences = {}
kicks = defaultdict(list)
interrupts = defaultdict(list)
threads = defaultdict(list)
wake = defaultdict(list)
resume = defaultdict(list)
waits = defaultdict(list)
events = Counter()
line = re.compile('^\\s*.*?-(\\d+)\\s+\\[(\\d+)\\].*?\\s(\\d+)\\.(\\d+):\\s+(\\w+):\\s+(.*)')

# Wait ends may have a detached driver name. Join by fence ID first.
for l in (d/'trace.txt').open():
    if not l.strip() or l.startswith('#'):
        continue
    a = line.match(l)
    assert a, l[:150]
    pid, cpu = (int(a[1]), int(a[2]))
    t = int(a[3]) * 10 ** 9 + int(a[4].ljust(9, '0'))
    ev, b = (a[5], a[6])
    events[ev] += 1
    if ev in ('drm_sched_job_queue','drm_sched_job_run'):
        m = re.search('fence=(\\d+):(\\d+), ring=([^,]+),', b)
        if m[3] not in core:
            continue
        key = (int(m[1]), int(m[2]))
        dst = q if ev.endswith('queue') else run
        assert key not in dst
        dst[key] = (t, core[m[3]], pid)
    elif ev=='drm_sched_job_done':
        m = re.fullmatch('fence=(\\d+):(\\d+) signaled', b)
        key = (int(m[1]), int(m[2]))
        assert key not in done
        done[key] = t
    elif ev.startswith('dma_fence_'):
        m = re.fullmatch('driver=(\\S+) timeline=(\\S+) context=(\\d+) seqno=(\\d+)', b)
        if ev.startswith('dma_fence_wait_'):
            waits[int(m[3]), int(m[4])].append((ev, t, pid))
            continue
        if not (m[1] == 'rocket' or (m[1] == 'drm_sched' and m[2] in core)):
            continue
        key = (m[1], int(m[3]), int(m[4]))
        if ev=='dma_fence_signaled':
            assert key not in fences
            fences[key] = (t, pid)
        else:raise ValueError(ev)
    elif ev.startswith('rocket_'):
        c = int(re.match('core=(\\d+)', b)[1])
        if ev=='rocket_job_kick':
            m = re.fullmatch('core=\\d+ context=(\\d+) seqno=(\\d+) task=(\\d+)', b)
            kicks[c].append((t, int(m[1]), int(m[2]), int(m[3]), pid))
        else:
            assert cpu == 7 and ev in ('rocket_irq_hard', 'rocket_irq_thread')
            (threads if ev.endswith('thread') else interrupts)[c].append((t, pid))
    elif ev=='sched_waking':wake[int(re.search(r' pid=(\d+)',b)[1])].append((t,pid))
    elif ev=='sched_switch':resume[int(re.search(r'next_pid=(\d+)',b)[1])].append(t)
assert len(q) == 7680 and set(q) == set(run) and (set(q) <= set(done)) and (len(fences) == 3 * len(q))
jobs = {}
used = set()

# Each core runs one sequence of kicks and IRQs at a time.
for c in range(3):
    order = sorted(((run[k][0], k) for k in q if run[k][1] == c))
    kk = kicks[c]
    ii = interrupts[c]
    tt = threads[c]
    assert len(kk) == len(ii) == len(tt)
    j = 0
    for start,k in order:
        push, dev, caller = q[k]
        assert dev == c and kk[j][3] == 0 and (kk[j][4] == run[k][2])
        first, ctx, seq = kk[j][:3]
        end = j + 1
        while end<len(kk) and kk[end][3]!=0:end+=1
        assert end - j in (1, 8)
        sched = fences['drm_sched', k[0] - 1, k[1]][0]
        assert (ctx, seq) not in used
        used.add((ctx, seq))
        hw = fences['rocket', ctx, seq][0]
        finish, signaler = fences['drm_sched', *k]
        assert push <= start <= first <= sched and hw <= done[k] <= finish
        for z in range(j,end):
            assert kk[z][1:4] == (ctx, seq, z - j) and kk[z][0] <= ii[z][0] <= tt[z][0]
            if z>j:assert tt[z-1][0]<=kk[z][0]
        assert tt[end - 1][0] <= hw
        jobs[k]=dict(core=c,chain=int(end-j==1),queue=start-push,dispatch=first-start,
            span=ii[end-1][0]-first,first_irq=ii[j][0]-first,thread=tt[end-1][0]-ii[end-1][0],
            hw=hw-tt[end-1][0],fence=finish-hw,irq_finish=finish-ii[end-1][0],total=finish-push)
        flight = sum((ii[z][0] - kk[z][0] for z in range(j, end)))
        inter = sum((tt[z][0] - ii[z][0] for z in range(j, end - 1)))
        rearm = sum((kk[z + 1][0] - tt[z][0] for z in range(j, end - 1)))
        assert jobs[k]['span'] == flight + inter + rearm
        a, b = waits[k]
        assert a[0] == 'dma_fence_wait_start' and b[0] == 'dma_fence_wait_end'
        assert a[2] == b[2] == caller and push <= a[1] <= finish <= b[1]
        w = wake[caller]
        rs = resume[caller]
        z = bisect.bisect_left(w, (finish, -1))
        when, source = w[z]
        assert source == signaler and when <= b[1]
        y = bisect.bisect_left(rs, when)
        assert rs[y] <= b[1]
        assert z + 1 == len(w) or w[z + 1][0] > b[1]
        jobs[k].update(flight=flight,inter=inter,rearm=rearm,wait=b[1]-a[1],
                       wake=when-finish,resume=rs[y]-when,finish_resume=rs[y]-finish,
                       after_resume=b[1]-rs[y],finish_return=b[1]-finish)
        j = end
    assert j == len(kk)

# Projections are serial even though each has three workers.
order = sorted(q, key=lambda k: q[k][0])
assert len(waits) == len(q) and set(q) == set(waits)
runs = {name: parse((d / (name + '.txt')).read_text().splitlines())[0] for name in ('off', 'on')}
records = []
lines = (d / 'on.txt').read_text().splitlines()
for n, row in enumerate(line.split() for line in lines if line.startswith('chain ')):
    group = order[192 * n:192 * (n + 1)]
    if n:
        assert max((waits[k][-1][1] for k in order[192 * (n - 1):192 * n])) <= q[group[0]][0]
    cnt = Counter((jobs[k]['core'] for k in group))
    factor = 1 if row[3].lower() == 'h' else 8
    assert [cnt[c] * factor for c in range(3)] == list(map(int, row[6:9]))
    assert all((jobs[k]['chain'] == int(factor == 1) for k in group))
    for k in group:
        v = jobs[k]
        records.append(dict(text=int(row[1]), round=int(row[2]), mode=row[3], **v))
assert len(records) == len(q)


def stats(values):
    v = sorted(values)
    return dict(n=len(v),mean=round(mean(v),4),median=median(v),minimum=min(v),
                p90=v[(9*len(v)-1)//10],maximum=max(v))

out = dict(projections_ms={}, jobs_us={}, events_all_devices=dict(events))
for label,rows in runs.items():
    out['projections_ms'][label] = {m: stats([r[m] for r in rows]) for m in rows[0]}
    for g,h in [('g','h'),('G','H')]:
        out['projections_ms'][label][g + '-' + h] = stats([round(r[g] - r[h], 6) for r in rows])
for m in 'ghGH':
    subset = [v for v in records if v['mode'] == m and v['round']]
    assert len(subset) == 1536
    out['jobs_us'][m]={k:stats([v[k]//1000 for v in subset])
                       for k in subset[0] if k not in ('text','round','mode','chain','core')}
print(json.dumps(out, indent=2))
