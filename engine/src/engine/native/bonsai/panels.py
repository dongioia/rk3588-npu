# SPDX-License-Identifier: AGPL-3.0-only
"""Generate a private Q2_0 comparison using the sibling GGML adapter."""
from pathlib import Path
src=Path(__file__).resolve().parent
def read(name):return (src/name).read_text()
s=read('ternary.inc')
body=s[s.index('static inline __attribute__'):s.index('static void tb_dot')]
body=body[:body.index('        const uint16x8_t a')] + '        const uint8x16_t v0=p,v1=q,v2=r,v3=t;\n'+body[body.index('        const float scale'):]
Path('panel_kernel.inc').write_text(s+'\n'+read('panels.inc')+'\n'+body.replace('tb_rows','tb_fast'))
hook="""
                if (tb_enabled==2 && src0->type==GGML_TYPE_Q2_0 && num_rows_per_vec_dot==1 &&
                    dst->type==GGML_TYPE_F32 && nb0==sizeof(float) && nb1%sizeof(float)==0 &&
                    ne12==1 && ne13==1 && src0->ne[2]==1 && src0->ne[3]==1 &&
                    ggml_is_contiguous(src0) && ne00%64==0) {
                    const block_q2_0 *bank=tb_panels(src0);
                    const int rows=ir1+4<=ir1_end && ir1+4<=iir1+blck_1?4:1;
                    for(int64_t ch=iir0;ch<MIN(iir0+blck_0_split,ir0_end_split);ch++)
                        tb_fast(ne00,rows,(float *)dst_col+ch,nb1/sizeof(float),
                            bank+ch*(ne00/64),src1_col,src1_col_stride);
                    ir1+=rows-1;
                    continue;
                }
"""
a=read('adapt.py')
key='                if (tb_enabled &&'
assert a.count(key)==1
Path('panel_build.py').write_text(a.replace('ternary.inc','panel_kernel.inc').replace(key,hook+key))
b=read('bench.cpp')
b=b.replace(' if(!index){',''' auto info=(size_t(*)(int*,double*,int))dlsym(RTLD_DEFAULT,"tb_info");
 if(!index){
 if(!write){
    check(info,"stats");
    mode(2);
    double cold=pass(ids.data(),n);
    check(mode(2)==1,"prefill coverage");
    pass(ids.data()+n,1);
    check(mode(0)==1,"decode coverage");
    int count;double ms;
    size_t bytes=info(&count,&ms,0);
    check(count && bytes,"packed");
    cout<<"panels "<<count<<" "<<bytes<<" "<<ms<<" "<<cold<<endl;
    llama_memory_clear(llama_get_memory(ctx),true);
 }
''')
b=b.replace('HCCH','PHHP').replace('CHHC','HPPH').replace("mode(c=='H')","mode(c=='P'?2:1)")
b=b.replace("mode(0)==(c=='H' && j==0)","mode(c=='P'?2:0)==(c=='P'||j==0)")
b=b.replace(' llama_free(ctx);',''' if(!write){
    auto info=(size_t(*)(int*,double*,int))dlsym(RTLD_DEFAULT,"tb_info");
    int count;double ms;
    size_t bytes=info(&count,&ms,1);
    cout<<"final "<<count<<" "<<bytes<<" "<<ms<<endl;
 }
 llama_free(ctx);''')
Path('panel_bench.cpp').write_text(b)
