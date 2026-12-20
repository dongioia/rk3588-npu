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
    with lock:print(time.monotonic(),*clocks,gpu,workers,file=f,flush=True)
    if clocks!=[2400000,2400000] or gpu!=1000000000:raise RuntimeError('clocks')
with open(sys.argv[1],'x') as f:
    proc=subprocess.Popen(sys.argv[2:])
    import threading
    lock=threading.Lock()
    stop=threading.Event()
    errors=[]
    def monitor():
        try:
            while not stop.wait(.15):
                if proc.poll() is not None:break
                sample(proc.pid)
        except BaseException as ex:
            errors.append(ex)
            if proc.poll() is None:proc.kill()
    backup=threading.Thread(target=monitor)
    backup.start()
    try:
        while proc.poll() is None:
            sample(proc.pid)
            time.sleep(.2)
    finally:
        stop.set()
        backup.join()
        if proc.poll() is None:proc.kill()
        proc.wait()
    if errors:raise errors[0]
    sys.exit(proc.returncode)
