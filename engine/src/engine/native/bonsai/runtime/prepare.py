# SPDX-License-Identifier: AGPL-3.0-only
"""Reuse the validated shaders and packed A76 kernel, without benchmark clocks."""
from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
# Generate the five queue layouts and both shaders. The worker has its own main.
runpy.run_path('ssm9.py')
runpy.run_path('panels.py')
with open('panel_kernel.inc','a') as f:
    f.write('\n'+(root/'route.inc').read_text())
p = Path('panel_build.py')
s = p.read_text()
assert s.count('patched=Path') == 1
p.write_text(s.replace('patched=Path',r'''
import hashlib
if hashlib.sha256(src.read_bytes()).hexdigest() != '27f9516458bd4beaa24945709fd07dbc26c62245cb3245b4dae419f2caa00673':
    raise ValueError('unexpected GGML CPU source')
s=s.replace('tb_enabled==2','tb_enabled>=2')
key='    ggml_barrier(params->threadpool);'
i=s.index(key,s.index('void ggml_compute_forward_mul_mat(\n'))+len(key)
s=s[:i]+'\n'+Path('split.inc').read_text()+s[i:]
patched=Path'''))
