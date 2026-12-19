# SPDX-License-Identifier: AGPL-3.0-only
"""Build a private GGML CPU backend from an existing Ninja build."""
import json,shlex,subprocess as sp,sys
from pathlib import Path
build=Path(sys.argv[1]).resolve()
entry,=[x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('/ggml-cpu/ggml-cpu.c')]
src=Path(entry['file'])
s=src.read_text()
key='static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {'
assert s.count(key)==1
s=s.replace(key,'''
typedef int (*lx_fn)(struct ggml_tensor *, int, int);
static lx_fn lx;
__attribute__((visibility("default"))) void lx_set(lx_fn fn);
void lx_set(lx_fn fn) { lx = fn; }
static void lx_original(struct ggml_compute_params *, struct ggml_tensor *);
'''+key+'''
    if (lx && tensor->op == GGML_OP_MUL_MAT && tensor->ne[0]==8960 &&
        params->nth==4 && tensor->ne[1]>=4 && tensor->ne[2]==1 && tensor->ne[3]==1) {
        int n = lx(tensor,params->ith,0);
        if (n==-1) {
            lx_original(params,tensor);
            ggml_barrier(params->threadpool);
            lx(tensor,params->ith,4);
            ggml_barrier(params->threadpool);
            return;
        }
        if (n>0) {
            struct ggml_tensor a=*tensor->src[1], out=*tensor;
            GGML_ASSERT(n%4==0 && a.ne[1]>=n && a.ne[1]==out.ne[1]);
            if (a.ne[1]>n) {
            a.data=(char*)a.data+n*a.nb[1];
            out.data=(char*)out.data+n*out.nb[1];
            a.ne[1]-=n;
            out.ne[1]-=n;
            a.nb[2]=a.nb[3]=a.ne[1]*a.nb[1];
            out.nb[2]=out.nb[3]=out.ne[1]*out.nb[1];
            out.src[1]=&a;
            lx_original(params,&out);
            }
            lx(tensor,params->ith,1);
            ggml_barrier(params->threadpool);
            lx(tensor,params->ith,2);
            ggml_barrier(params->threadpool);
            lx(tensor,params->ith,3);
            return;
        }
    }
    lx_original(params,tensor);
}
static void lx_original(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
''')
patched=Path('lx.c').absolute()
patched.write_text(s)
args=shlex.split(entry['command'])
obj=args[args.index('-o')+1]
args[args.index(str(src))]=str(patched)
args[args.index(obj)]=str(patched)+'.o'
assert '-MF' not in args and '-MD' not in args
sp.run(args+['-I'+str(src.parent)],cwd=build,check=True)
link,=[x for x in sp.check_output(['ninja','-t','commands','ggml-cpu'],cwd=build,text=True).splitlines() if ' -o bin/libggml-cpu.so' in x]
args=shlex.split(link.split(' && ')[1])
args[args.index(obj)]=str(patched)+'.o'
args[args.index('-o')+1]=str(Path('libggml-cpu.so.1').absolute())
sp.run(args,cwd=build,check=True)
