# SPDX-License-Identifier: AGPL-3.0-only
"""Separate processes, warm file cache, byte checks outside the timers."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

def sample(pid,log):
    clocks=[int(Path('/sys/devices/system/cpu/cpufreq/policy'+i+'/scaling_cur_freq').read_text()) for i in '46']
    gpu=int(Path('/sys/class/devfreq/fb000000.gpu/cur_freq').read_text())
    workers=0
    for p in Path('/proc/'+str(pid)+'/task').glob('*'):
        try:
            if not os.sched_getaffinity(int(p.name))<=set(range(4,8)):
                raise RuntimeError('affinity')
            workers+=1
        except ProcessLookupError:
            pass
    print(time.monotonic(),*clocks,gpu,workers,file=log,flush=True)
    if clocks!=[2400000,2400000] or gpu!=1000000000:
        raise RuntimeError('clocks')

binary,model,label,system=sys.argv[1:]
if os.sched_getaffinity(0)!=set(range(4,8)):
    raise RuntimeError('affinity')
with open(model,'rb') as f:
    while f.read(4<<20):
        pass
ref=None
with open('native.freq','x') as log:
    for rep in range(5):
        for mode in (('base','packed') if rep in (0,1,4) else ('packed','base')):
            print('start',rep,mode,flush=True)
            with tempfile.TemporaryFile() as raw:
                fd=raw.fileno()
                env=dict(os.environ,RK_ARM_RESULT_FD=str(fd))
                p=subprocess.Popen([binary,model,label,system,mode],env=env,pass_fds=(fd,))
                try:
                    while p.poll() is None:
                        sample(p.pid,log)
                        time.sleep(.2)
                finally:
                    if p.poll() is None:
                        p.kill()
                    p.wait()
                if p.returncode or not raw.tell():
                    raise RuntimeError('run')
                raw.seek(0)
                digest=hashlib.file_digest(raw,'sha256').digest()
                if ref is None:
                    ref=digest
                if ref!=digest:
                    raise RuntimeError('first request mismatch')
                print('matched',rep,mode,flush=True)
