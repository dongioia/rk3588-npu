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
// One active graph. Each thread has local metadata for the same shared output.
static const void * lx_rows;
static int lx_verify;
static _Thread_local int lx_share;
__attribute__((visibility("default"))) void lx_bind_rows(const void *p, int verify);
void lx_bind_rows(const void *p, int verify){ lx_rows=p; lx_verify=verify; }
const void *lx_activation(int *verify);
const void *lx_activation(int *verify){
    *verify=lx_verify;
    if(lx_share!=1)return NULL;
    lx_share=2;
    return lx_rows;
}
static float lx_tail[64*4352];
__attribute__((visibility("default"))) void lx_set(lx_fn fn);
void lx_set(lx_fn fn) { lx = fn; }
static void lx_original(struct ggml_compute_params *, struct ggml_tensor *);
'''+key+'''
    if (lx && tensor->op == GGML_OP_MUL_MAT && tensor->ne[0]==8960 &&
        params->nth==4 && (tensor->ne[1]==64 || tensor->ne[1]==1) && tensor->ne[2]==1 && tensor->ne[3]==1) {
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
            GGML_ASSERT((n%4==0 || n==1) && a.ne[1]>=n && a.ne[1]==out.ne[1]);
            if (lx(tensor,params->ith,5)) {
                struct ggml_tensor w=*tensor->src[0], in=a, right=out;
                GGML_ASSERT(n<=64 && w.ne[0]==1536 && w.ne[1]==8960 &&
                            w.type==GGML_TYPE_Q4_K && ggml_is_contiguous(&w));
                w.data=(char*)w.data+4608*w.nb[1];
                w.ne[1]=4352;
                w.nb[2]=w.nb[3]=4352*w.nb[1];
                in.ne[1]=n;
                in.nb[2]=in.nb[3]=n*in.nb[1];
                right.ne[0]=4352;
                right.ne[1]=n;
                right.nb[1]=4352*sizeof(float);
                right.nb[2]=right.nb[3]=n*right.nb[1];
                right.src[0]=&w;
                right.src[1]=&in;
                right.data=lx_tail;
                lx_share=lx(tensor,params->ith,10);
                lx_original(params,&right);
                GGML_ASSERT(!lx_share || lx_share==2);
                lx_share=0;
                ggml_barrier(params->threadpool);
                for(int r=params->ith;r<n;r+=params->nth)
                    memcpy((float*)out.data+r*8960+4608,lx_tail+r*4352,4352*sizeof(float));
                ggml_barrier(params->threadpool);
            }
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
key="const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);"
assert s.count(key)==1
s=s.replace(key,"""
        if(lx && state->ith==0) {
            lx(node,0,6);
            if(node->op==GGML_OP_RMS_NORM && node->ne[1]==64 && node_n+1<cgraph->n_nodes)
                lx(cgraph->nodes[node_n+1],0,7);
        }
        """+key)
key="ggml_compute_forward(&params, node);"
assert s.count(key)==1
s=s.replace(key,"""
            const bool meter=lx && node->op==GGML_OP_MUL_MAT && node->ne[0]==8960 &&
                node->ne[1]==64 && params.nth==4;
            if(meter)lx(node,state->ith,8);
            ggml_compute_forward(&params, node);
            if(meter)lx(node,state->ith,9);
""")
patched=Path('lx.c').absolute()
patched.write_text(s)
args=shlex.split(entry['command'])
obj=args[args.index('-o')+1]
args[args.index(str(src))]=str(patched)
args[args.index(obj)]=str(patched)+'.o'
assert '-MF' not in args and '-MD' not in args
sp.run(args+['-I'+str(src.parent)],cwd=build,check=True)
# Only the selected CPU remainder sees the captured Q8_K activation.
rep,=[x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('/ggml-cpu/repack.cpp')]
rp=Path(rep['file'])
rs=rp.read_text()
anchor="for (int64_t i11 = ith * 4; i11 < ne11 - ne11 % 4; i11 += nth * 4) {"
i=rs.index(anchor,rs.index("void forward_mul_mat("))
rs=rs[:i]+"""
            int verify=0;
            const auto * shared=static_cast<const block_q8_K *>(lx_activation(&verify));
            if(shared){
                GGML_ASSERT(INTER_SIZE==4 && PARAM_TYPE==GGML_TYPE_Q8_K && ne10==1536 &&
                    ne11<=64 && ne11%4==0 && ne12==1 && ne01==4352 && nth==4);
                for(int r=4*ith;r<ne11;r+=4*nth){
                    auto * packed=reinterpret_cast<block_q8_Kx4 *>(wdata_ptr+r*nbw1);
                    for(int b=0;b<6;b++){
                        for(int lane=0;lane<4;lane++){
                            auto &q=shared[(r+lane)*6+b];
                            packed[b].d[lane]=q.d;
                            for(int k=0;k<64;k++)
                                memcpy(packed[b].qs+16*k+lane*4,q.qs+k*4,4);
                            for(int k=0;k<16;k++)
                                packed[b].bsums[k/4*16+lane*4+k%4]=q.bsums[k];
                        }
                    }
                    if(verify){
                        alignas(64) block_q8_Kx4 check[6];
                        ggml_quantize_mat_t<INTER_SIZE, PARAM_TYPE>((float *)(data_ptr+r*nb11),check,4,ne10);
                        GGML_ASSERT(!memcmp(check,packed,sizeof check));
                    }
                }
            }else """+rs[i:]
rs='extern "C" const void *lx_activation(int *);'+chr(10)+rs
dst=Path('lx-repack.cpp').absolute()
dst.write_text(rs)
rargs=shlex.split(rep['command'])
robj=rargs[rargs.index('-o')+1]
rargs[rargs.index(str(rp))]=str(dst)
rargs[rargs.index(robj)]=str(dst)+'.o'
sp.run(rargs+['-I'+str(rp.parent)],cwd=build,check=True)
link,=[x for x in sp.check_output(['ninja','-t','commands','ggml-cpu'],cwd=build,text=True).splitlines() if ' -o bin/libggml-cpu.so' in x]
args=shlex.split(link.split(' && ')[1])
args[args.index(obj)]=str(patched)+'.o'
args[args.index(robj)]=str(dst)+'.o'
args[args.index('-o')+1]=str(Path('libggml-cpu.so.1').absolute())
sp.run(args,cwd=build,check=True)
