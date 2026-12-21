# SPDX-License-Identifier: AGPL-3.0-only
"""Two independent samplers for one benchmark process on the A76 cluster."""
import os, subprocess, sys, time
from pathlib import Path

def read(pid):
    clocks=[int(Path('/sys/devices/system/cpu/cpufreq/policy'+i+'/scaling_cur_freq').read_text()) for i in '46']
    gpu=int(Path('/sys/class/devfreq/fb000000.gpu/cur_freq').read_text())
    workers=0
    for t in Path('/proc',str(pid),'task').glob('*'):
        try:
            if not os.sched_getaffinity(int(t.name))<=set(range(4,8)):raise RuntimeError('affinity')
            workers+=1
        except ProcessLookupError:pass
    if clocks!=[2400000,2400000] or gpu!=1000000000:raise RuntimeError('clock')
    return (time.monotonic(),*clocks,gpu,workers)

if __name__=='__main__':
    if os.sched_getaffinity(0)!=set(range(4,8)):raise RuntimeError('mask')
    result=Path(sys.argv[1])
    with result.open('x') as out:
        p=subprocess.Popen(sys.argv[2:])
        child=os.fork()
        if not child:
            try:
                with Path(str(result)+'.second').open('x') as f:
                    while True:
                        row=read(p.pid)
                        if not row[-1]:break
                        print(*row,file=f,flush=True)
                        time.sleep(.17)
            except BaseException:
                try:os.kill(p.pid,9)
                except ProcessLookupError:pass
                os._exit(1)
            os._exit(0)
        rows=[]
        try:
            while p.poll() is None:
                row=read(p.pid)
                if row[-1]:rows.append(row)
                time.sleep(.2)
        finally:
            if p.poll() is None:p.kill()
            p.wait()
            status=os.waitpid(child,0)[1]
        if status or p.returncode:raise RuntimeError('run')
        for line in Path(str(result)+'.second').read_text().splitlines():
            t,*v=line.split()
            rows.append((float(t),*map(int,v)))
        rows.sort()
        # Two processes can read the same tick. Both have already
        # checked affinity and frequencies. Keep one row per tick.
        last=None
        for row in rows:
            if row[0]==last:continue
            print(*row,file=out)
            if last is not None and not 0<row[0]-last<=2:
                raise RuntimeError(f'sample gap {last} {row[0]}')
            last=row[0]
        if last is None:raise RuntimeError('empty samples')
