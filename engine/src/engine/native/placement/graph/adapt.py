# SPDX-License-Identifier: AGPL-3.0-only
"""Apply the single-model graph hook to the pinned private GGML build."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
src=(root/'../../lxask/adapt.py').read_text()
base=src[:src.index("key='static void ggml_compute_forward")]
link=src[src.index("patched=Path"):]
exec(base)
if hashlib.sha256(src.read_bytes()).hexdigest()!='27f9516458bd4beaa24945709fd07dbc26c62245cb3245b4dae419f2caa00673':
    raise ValueError('GGML revision')
def change(old,new):
    global s
    if s.count(old)!=1:
        raise ValueError(old)
    s=s.replace(old,new)
key='static int ggml_cpu_try_fuse_ops('
change(key,(root/'hook.inc').read_text()+'\n'+key)
key='    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit'
change(key,'    struct ggml_tensor *pending=NULL;\n'+key)
key='const int n_fused = ggml_cpu_try_fuse_ops'
change(key,'''bool paired=shared_run && !params.use_ref && !cplan->abort_callback &&
            params.nth==4 && shared_step(&params,cgraph,node_n,&pending);
        const int n_fused = paired ? -1 : ggml_cpu_try_fuse_ops''')
change('node_n += n_fused;\n        } else {','node_n += n_fused;\n        } else if (!paired) {')
if sys.argv[2:]==['prefix']:
    # Recompile the pinned GGML translation unit with its original flags.
    ops,=[x for x in json.loads((build/'compile_commands.json').read_text())
          if x['file'].endswith('/ggml-cpu/ops.cpp')]
    original=Path(ops['file'])
    if hashlib.sha256(original.read_bytes()).hexdigest()!='0632cb38024d4d6d1553fbb846f5661c51fe2bcc1f5603aeb9477cfc2e34da44':
        raise ValueError('unverified attention implementation')
    code=original.read_text()
    condition='neq1 >= Q_TILE_SZ);'
    if code.count(condition)!=1:
        raise ValueError('attention threshold')
    target=Path('prefix_ops.cpp').resolve()
    target.write_text("""
#include <atomic>
static std::atomic<bool> lx_suffix{false};
extern "C" void lx_tiled_suffix(bool);
extern "C" __attribute__((visibility("default"))) void lx_tiled_suffix(bool active) {
    lx_suffix.store(active);
}
""" + code.replace(condition,'(neq1 >= Q_TILE_SZ || (neq1 > 1 && lx_suffix.load())));'))
    cmd=shlex.split(ops['command'])
    old=cmd[cmd.index('-o')+1]
    new=str(target)+'.o'
    cmd[cmd.index(str(original))]=str(target)
    cmd[cmd.index(old)]=new
    assert '-MF' not in cmd and '-MD' not in cmd
    sp.run(cmd+['-I'+str(original.parent)],cwd=build,check=True)
    anchor="args[args.index(obj)]=str(patched)+'.o'"
    before,match,after=link.rpartition(anchor)
    if not match:
        raise ValueError('GGML link command')
    link=before+"args[args.index(old)]=new\n"+match+after
exec(link)
