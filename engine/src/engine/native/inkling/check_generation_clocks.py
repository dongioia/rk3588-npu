# SPDX-License-Identifier: AGPL-3.0-only
import time,subprocess,sys
from pathlib import Path
paths=[Path('/sys/devices/system/cpu/cpufreq/policy'+i) for i in '046']
def check():
 v=[int((p/'scaling_cur_freq').read_text()) for p in paths]
 if int(Path('/sys/class/devfreq/fb000000.gpu/cur_freq').read_text())!=1000000000:raise RuntimeError('GPU clock')
 print(time.monotonic(),*v,file=f,flush=True)
 if v!=[1800000,2400000,2400000]:raise RuntimeError('clocks')
for p in paths:
 assert (p/'scaling_governor').read_text().strip()=='performance'
 assert (p/'cpuinfo_max_freq').read_text()==(p/'scaling_max_freq').read_text()
with open('freq','x') as f:
 check()
 proc=subprocess.Popen(sys.argv[1:])
 try:
    while proc.poll() is None:
        check()
        time.sleep(.5)
    check()
 finally:
    if proc.poll() is None:proc.kill()
 sys.exit(proc.wait())
