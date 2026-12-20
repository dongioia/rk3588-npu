# SPDX-License-Identifier: AGPL-3.0-only
"""Add a synchronous graph boundary around concurrent Vulkan and A76 work."""
from pathlib import Path
import runpy
src=Path(__file__).resolve().parent
runpy.run_path(str(src/'panels.py'))
def replace_once(s,key,val):
    if s.count(key)!=1:raise ValueError(key)
    return s.replace(key,val)
Path('joint.comp').write_text(replace_once((src/'gate.comp').read_text(),'const int N=2304;', 'int N=int(gl_NumWorkGroups.x)*64;'))
f=Path('panel_kernel.inc')
f.write_text(f.read_text()+'''
typedef void (*tb_queue_fn)(int,int,const void *,const void *,float *);
static tb_queue_fn tb_queue;
__attribute__((visibility("default"))) void tb_bind(tb_queue_fn fn);
void tb_bind(tb_queue_fn fn){tb_queue=fn;}
''')
hook='''
    if ((tb_enabled==3 || tb_enabled==4) && src0->type==GGML_TYPE_Q2_0 && src1->type==GGML_TYPE_F32 &&
        vec_dot_type==GGML_TYPE_Q8_0 && ne00==4096 && ne10==4096 && ne11==64 &&
        ne02==1 && ne03==1 && ne12==1 && ne13==1 && ne01>=2304 && ne01<=32768 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && dst->type==GGML_TYPE_F32 &&
        (strstr(src0->name,".ffn_gate.weight") || strstr(src0->name,".ffn_up.weight"))) {
        GGML_ASSERT(tb_queue && nth==4 && ne0==ne01 && ne1==64 && params->wdata);
        int cols=tb_enabled==3?(ne01/192)*64:0;
        const char *q=(const char*)params->wdata;
        if(!ith && cols)tb_queue(cols,ne01,src0->data,q,NULL);
        const block_q2_0 *w=tb_panels(src0);
        const int lo=cols+(ne01-cols)*ith/nth, hi=cols+(ne01-cols)*(ith+1)/nth;
        const size_t stride=128*sizeof(block_q8_0);
        for(int ch=lo;ch<hi;ch++)for(int i=0;i<64;i+=4)
            tb_fast(4096,4,(float*)dst->data+i*ne01+ch,ne01,w+ch*64,q+i*stride,stride);
        if(!ith && cols)tb_queue(cols,ne01,src0->data,q,(float*)dst->data);
        ggml_barrier(params->threadpool);
        ggml_compute_forward_mul_mat_scale(params,dst);
        return;
    }
'''
p=Path('panel_build.py')
a=p.read_text()
i=a.index("patched=Path")
a=a[:i]+'''s=s.replace("tb_enabled==2","tb_enabled>=2")
key="    ggml_barrier(params->threadpool);"
i=s.index(key,s.index("void ggml_compute_forward_mul_mat(\\n"))+len(key)
s=s[:i]+'''+repr(hook)+'''+s[i:]
'''+a[i:]
p.write_text(a)
p=Path('panel_bench.cpp')
s=p.read_text()
s=replace_once(s,'int main(', '#include "joint.inc"\nint main(')
s=replace_once(s,' check((mode==nullptr)==write,"backend selection");','''
 check(mode&&!write,"joint mode");
 auto bind_queue=(void(*)(decltype(&joint::run)))dlsym(RTLD_DEFAULT,"tb_bind");
 check(bind_queue,"bind");
 bind_queue(joint::run);''')
s=replace_once(s,' pass(ids.data(),n);\n pass(ids.data()+n,1);',''' mode(3);
 pass(ids.data(),n);
 check(mode(2)&&joint::calls>0,"warm GPU");
 pass(ids.data()+n,1);
 mode(0);
 cout<<"queue "<<joint::width<<" "<<joint::calls<<" "<<joint::bank.size()<<" "<<joint::prepare_ms<<endl;
 joint::calls=0;''')
s=s.replace('PHHP','GFPPFG').replace('HPPH','PFGGFP')
s=replace_once(s,"if(mode)mode(c=='P'?2:1);","if(mode)mode(c=='G'?3:c=='F'?4:2);")
s=replace_once(s,"mode(c=='P'?2:0)==(c=='P'||j==0)","mode(2)==1")
s=replace_once(s,' rusage ru{};', ''' check(joint::calls==(c=='G'?joint::bank.size():0),"GPU count");
 joint::calls=0;
 rusage ru{};''')
s=replace_once(s,' llama_free(ctx);',' joint::queue.reset();joint::bank.clear();\n llama_free(ctx);')
p.write_text(s)
