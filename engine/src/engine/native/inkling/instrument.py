# SPDX-License-Identifier: AGPL-3.0-only
"""Recompile only a scratch copy of the pinned GGML worker, preserving the original build."""
from pathlib import Path
import hashlib, shlex, subprocess, sys

build = Path(sys.argv[1]).resolve() / 'build'
out = Path.cwd()
commands = subprocess.check_output(['ninja', '-t', 'commands', 'ggml-cpu'], cwd=build, text=True).splitlines()
cc, = [shlex.split(c) for c in commands if c.endswith('/ggml-cpu.c')]
link, = [shlex.split(c) for c in commands if '-Wl,-soname,libggml-cpu.so.1 ' in c]
src = Path(cc[-1])
if hashlib.sha256(src.read_bytes()).hexdigest() != '27f9516458bd4beaa24945709fd07dbc26c62245cb3245b4dae419f2caa00673':
    raise ValueError('GGML worker revision')
s = src.read_text()
a = '        if (node_n + 1 < cgraph->n_nodes) {\n            ggml_barrier(state->threadpool);\n        }'
if s.count(a) != 1:
    raise ValueError('worker boundary')
s = s.replace(a, a+'''
        if (state->ith == 0) {
            extern void ink_stamp(int, int);
            ink_stamp(node_n - n_fused, node_n);
        }''')
(out/'worker.c').write_text(s)
if link[:2] != [':','&&'] or link[-2:] != ['&&',':']:
    raise ValueError('link')
link = link[2:-2]
obj = cc[cc.index('-o')+1]
if link.count(obj) != 1:
    raise ValueError('object')
link[link.index(obj)] = str(out/'worker.o')
link[link.index('-o')+1] = str(out/'libggml-cpu.so.1')
cc = cc[:cc.index('-MD')] + ['-I'+str(src.parent), '-o', str(out/'worker.o'), '-c', str(out/'worker.c')]
for cmd in (cc,link):
    subprocess.run(cmd, check=True, cwd=build)

# Only the benchmark copy gets labels. The kernels and graph edges stay unchanged.
for name, edits in {
    'graph.cpp': [
                  ('        auto probs =\n            ggml_reshape_2d', '        route_ids=ids;\n        auto probs =\n            ggml_reshape_2d')],
    'adaptive.inc': [('        auto y=ggml_mul_mat_id_ext(c,w,x,cold,scale,nullptr);',
                      '        ggml_set_name(cold,"gate.route");\n        auto y=ggml_mul_mat_id_ext(c,w,x,cold,scale,nullptr);'),
                     ('return ggml_map_custom2_inplace(c,y,cold,fill,GGML_N_TASKS_MAX,this);',
                      'return ggml_set_name(ggml_map_custom2_inplace(c,y,cold,fill,GGML_N_TASKS_MAX,this),"gate.arm");')],
    'down.inc': [('        auto output=ggml_new_tensor_3d(c,GGML_TYPE_F32,H,8,n);',
                  '        ggml_set_name(ready,"down.pack");\n        auto output=ggml_new_tensor_3d(c,GGML_TYPE_F32,H,8,n);'),
                 ('return ggml_map_custom2_inplace(c,output,ready,run,GGML_N_TASKS_MAX,this);',
                  'return ggml_set_name(ggml_map_custom2_inplace(c,output,ready,run,GGML_N_TASKS_MAX,this),"down.arm");')]
}.items():
    path=Path(name)
    text=path.read_text()
    for before, after in edits:
        if text.count(before)!=1:
            raise ValueError(before)
        text=text.replace(before,after)
    path.write_text(text)
