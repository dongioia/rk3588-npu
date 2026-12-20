# SPDX-License-Identifier: AGPL-3.0-only
"""Instrument the pinned GGML executor without adding a graph barrier."""
from pathlib import Path
import runpy
change=runpy.run_path(str(Path(__file__).with_name('length9.py')))['change']
p=Path('panel_kernel.inc')
p.write_text(p.read_text()+Path('ops9.inc').read_text())
p=Path('panel_build.py')
s=p.read_text()
patch='''
import hashlib
if hashlib.sha256(src.read_bytes()).hexdigest()!='27f9516458bd4beaa24945709fd07dbc26c62245cb3245b4dae419f2caa00673':
    raise ValueError("unexpected GGML CPU source")
start="        const int n_fused = ggml_cpu_try_fuse_ops"
assert s.count(start)==1
s=s.replace(start, """        const int ow=state->ith;
        const int oi=op_on?op_workers[ow].count:0;
        if(op_on)GGML_ASSERT(params.nth==4 && oi<OP_CAP);
        const int onode=node_n;
        const int64_t oc=op_on?op_ns(CLOCK_THREAD_CPUTIME_ID):0;
        const int64_t ot=op_on && !ow?op_ns(CLOCK_MONOTONIC):0;
""" + start)
pos=s.index("        if (node_n + 1 < cgraph->n_nodes)",s.index(start))
end=s.index("    }",s.index("ggml_barrier(state->threadpool);",pos))+5
s=s[:end]+"""
        if(op_on){
            const int64_t elapsed=ow?0:op_ns(CLOCK_MONOTONIC)-ot;
            op_workers[ow].cpu[oi]=op_ns(CLOCK_THREAD_CPUTIME_ID)-oc;
            op_workers[ow].index[oi]=onode;
            op_workers[ow].count++;
            if(!ow){
                const struct ggml_tensor *a=node->src[0], *b=node->src[1];
                op_rows[oi].wall=elapsed;
                op_rows[oi].fused=n_fused;
                op_rows[oi].op=ggml_op_name(node->op);
                op_rows[oi].type=a?ggml_type_name(a->type):"-";
                memcpy(op_rows[oi].name,node->name,GGML_MAX_NAME);
                if(a)memcpy(op_rows[oi].weight,a->name,GGML_MAX_NAME);
                if(b)memcpy(op_rows[oi].rhs,b->name,GGML_MAX_NAME);
                op_rows[oi].k=a?a->ne[0]:0;
                op_rows[oi].n=a?a->ne[1]:0;
                op_rows[oi].rows=b?b->ne[1]:0;
            }
        }
""" + s[end:]
key="if(!ith && cols)tb_queue(cols,ne01,ne11,src0->data,q,NULL);"
assert s.count(key)==1
s=s.replace(key,"if(!ith && op_on)op_rows[op_workers[0].count].covered=1; "+key)
'''
p.write_text(change(s,'patched=Path',patch+'\npatched=Path'))

p=Path('panel_bench.cpp')
s=p.read_text()
s=change(s,'static void route(', 'static long long spans[62];\nstatic void route(')
s=change(s,'a.all+=now-a.begin;', '''check(a.ends<62,"span count");
        spans[a.ends]=now-a.begin;
        a.all+=spans[a.ends];''')
s=change(s,' int index=0;', ''' auto profile=(void(*)(int))dlsym(RTLD_DEFAULT,"tb_profile");
 auto dump=(void(*)(int,int,const long long*,int))dlsym(RTLD_DEFAULT,"tb_dump");
 check(profile&&dump,"profiler");
 int index=0;''')
s=change(s,' long start=ftell(ref);',''' long start=ftell(ref);
 if(n!=64){
    check(fseek(ref,n*sizeof(llama_token)+17L*(nv*sizeof(float)+sizeof(llama_token)),SEEK_CUR)==0,"skip");
    index++;
    continue;
 }''')
s=change(s,'(index+round)%2?"RH":"HR"', '(index/3+round)%2?"TR":"RT"')
s=change(s,"half9::resident=c=='R';","half9::resident=true;")
s=change(s,' mode(policy);',' profile(c==\'T\');\n mode(policy);')
s=change(s,' check(half9::calls==62',' profile(0);\n check(half9::calls==62')
s=change(s,' check(!half9::calls,"CPU decode");',''' check(!half9::calls,"CPU decode");
 if(c=='T')dump(index,round,spans,62);''')
i=s.index(' for(const auto &[key,slot]')
s=s[:i]+''' check(half9::initialized==((1ULL<<63)-2),"resident initialization");
''' + s[s.index(' cout<<"banks "',i):]
p.write_text(s)
