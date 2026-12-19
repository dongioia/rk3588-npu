# SPDX-License-Identifier: AGPL-3.0-only
"""Build a private GGML CPU backend from an existing Ninja build."""
import json,shlex,subprocess as sp,sys
from pathlib import Path
build=Path(sys.argv[1]).resolve()
entry,=[x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('/ggml-cpu/ggml-cpu.c')]
src=Path(entry['file'])
s=src.read_text()
s=Path("trace.inc").read_text()+"\n"+s
key="        const int n_fused = ggml_cpu_try_fuse_ops"
assert s.count(key)==1
s=s.replace(key,"""        struct h_event *he=NULL;
        if(!state->ith && h_token && node->name[0]=='h' && (node->name[1]=='1'||node->name[1]=='2') && node->name[2]=='_'){
            GGML_ASSERT(h_count<65536);
            he=h_events+h_count++;
            he->layer=atoi(node->name+3);he->token=h_token;he->kind=node->name[1]-48;
            he->type=node->src[0]?(int)node->src[0]->type:-1;
            he->begin=h_now();
        }
"""+key)
key="        if (state->ith == 0 && cplan->abort_callback"
assert s.count(key)==1
s=s.replace(key,"        if(he)he->end=h_now();\n"+key)
key="            ggml_barrier(state->threadpool);\n        }"
assert s.count(key)==1
s=s.replace(key,key+"\n        if(he)he->release=h_now();")
patched=Path('trace.c').absolute()
patched.write_text(s)
args=shlex.split(entry['command'])
obj=args[args.index('-o')+1]
args[args.index(str(src))]=str(patched)
args[args.index(obj)]=str(patched)+'.o'
assert '-MF' not in args and '-MD' not in args
sp.run(args+['-mcpu=cortex-a76','-I'+str(src.parent)],cwd=build,check=True)
link,=[x for x in sp.check_output(['ninja','-t','commands','ggml-cpu'],cwd=build,text=True).splitlines() if ' -o bin/libggml-cpu.so' in x]
args=shlex.split(link.split(' && ')[1])
args[args.index(obj)]=str(patched)+'.o'
args[args.index('-o')+1]=str(Path('libggml-cpu.so.1').absolute())
sp.run(args,cwd=build,check=True)
