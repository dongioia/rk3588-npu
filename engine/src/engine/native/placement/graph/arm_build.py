# SPDX-License-Identifier: AGPL-3.0-only
"""Build a private CPU library from a pinned, unmodified GGML Ninja tree."""
import hashlib,json,shlex,subprocess as sp,sys
from pathlib import Path
build=Path(sys.argv[1]).resolve()
source=Path(__file__).resolve().parent
entry,=[x for x in json.loads((build/'compile_commands.json').read_text())
        if x['file'].endswith('/ggml-cpu/repack.cpp')]
original=Path(entry['file'])
if hashlib.sha256(original.read_bytes()).hexdigest()!='7eab913f56d2aee7b424c7c47cf0d9eebf8f25b4866429b1e8f3ff4c7ca8f503':
    raise ValueError('repack revision')
s=original.read_text()
def replace(old,new):
    global s
    if s.count(old)!=1:
        raise ValueError(old)
    s=s.replace(old,new)
replace('#include "repack.h"','#include "repack.h"\n#include "arm_tile.hpp"')
key='ggml_repack_get_optimal_repack_type(const struct ggml_tensor * cur) {'
replace(key,key+'''
    if(ggml_n_dims(cur)!=2 || !ggml_cpu_has_dotprod() ||
       !((cur->type==GGML_TYPE_Q4_K && cur->ne[0]%256==0 && cur->ne[1]%8==0) ||
         (cur->type==GGML_TYPE_Q8_0 && cur->ne[0]%64==0 && cur->ne[1]%4==0)))return nullptr;
''')
replace('forward_mul_mat(params, op);','rk_tile::run(params, op);')
replace('auto OK            = tensor_traits->repack(tensor, data, size);',
        'GGML_ASSERT(tensor_traits); auto OK = rk_tile::pack(tensor, data, size);')
target=Path('arm_backend.cpp').resolve()
target.write_text(s)
args=shlex.split(entry['command'])
old=args[args.index('-o')+1]
new=str(target)+'.o'
args[args.index(str(original))]=str(target)
args[args.index(old)]=new
assert '-MF' not in args and '-MD' not in args
sp.run(args+['-I'+str(original.parent),'-I'+str(source),'-ffp-contract=off'],cwd=build,check=True)
cpu=original.parent/'ggml-cpu.c'
if hashlib.sha256(cpu.read_bytes()).hexdigest()!='27f9516458bd4beaa24945709fd07dbc26c62245cb3245b4dae419f2caa00673':
    raise ValueError('CPU revision')
s=cpu.read_text()
key='    if (!params->use_ref && src1->type != vec_dot_type) {'
replace(key,key+"""
        extern bool rk_arm_mapped(const struct ggml_compute_params *, struct ggml_tensor *);
        if (rk_arm_mapped(params,dst)) {
            ggml_compute_forward_mul_mat_scale(params,dst);
            return;
        }
""")
target=Path('arm_mapped.c').resolve()
target.write_text(s)
entry,=[x for x in json.loads((build/'compile_commands.json').read_text()) if x['file']==str(cpu)]
args=shlex.split(entry['command'])
old_cpu=args[args.index('-o')+1]
new_cpu=str(target)+'.o'
args[args.index(str(cpu))]=str(target)
args[args.index(old_cpu)]=new_cpu
assert '-MF' not in args and '-MD' not in args
sp.run(args+['-I'+str(cpu.parent)],cwd=build,check=True)
line,=[x for x in sp.check_output(['ninja','-t','commands','ggml-cpu'],cwd=build,text=True).splitlines()
       if ' -o bin/libggml-cpu.so' in x]
cmd=shlex.split(line.split(' && ')[1])
cmd[cmd.index(old)]=new
cmd[cmd.index(old_cpu)]=new_cpu
cmd[cmd.index('-o')+1]=str(Path('libggml-cpu.so.1').resolve())
sp.run(cmd,cwd=build,check=True)
