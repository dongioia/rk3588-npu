# SPDX-License-Identifier: AGPL-3.0-only
import os,time,subprocess,sys
from pathlib import Path
assert os.sched_getaffinity(0)==set(range(4,8))
def sample(pid):
    clocks=[int(Path('/sys/devices/system/cpu/cpufreq/policy'+i+'/scaling_cur_freq').read_text()) for i in '46']
    gpu=int(Path('/sys/class/devfreq/fb000000.gpu/cur_freq').read_text())
    workers=0
    for p in Path('/proc/'+str(pid)+'/task').glob('*'):
        try:
            if not os.sched_getaffinity(int(p.name))<=set(range(4,8)):raise RuntimeError('affinity')
            workers+=1
        except ProcessLookupError:pass
    print(time.monotonic(),*clocks,gpu,workers,file=f,flush=True)
    if clocks!=[2400000,2400000] or gpu!=1000000000:raise RuntimeError('clocks')
with open(sys.argv[1],'x') as f:
    proc=subprocess.Popen(sys.argv[2:])
    try:
        while proc.poll() is None:
            sample(proc.pid)
            time.sleep(.5)
    finally:
        if proc.poll() is None:proc.kill()
    sys.exit(proc.wait())
