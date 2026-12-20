# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
src=Path(__file__).resolve().parent
a=(src/'adapt.py').read_text()
k='                if (tb_enabled &&'
assert a.count(k)==1
a=a.replace(k,'''                if (tb_enabled && ir1==0 && iir0==0 && ne11==64 &&
                    src0->type==GGML_TYPE_Q2_0 && strcmp(src0->name,"blk.0.ffn_gate.weight")==0) {
                    static int captures;
                    GGML_ASSERT(ggml_is_contiguous(src0) && nb01==ne00/64*sizeof(block_q2_0));
                    GGML_ASSERT(ne00==4096 && ne01>=2304 && src1_col_stride==ne00/32*sizeof(block_q8_0));
                    if(captures<2){
                        FILE *f=fopen(captures?"queue.q8":"porto.q8","wbx");
                        GGML_ASSERT(f && fwrite(src1_col,src1_col_stride,64,f)==64 && !fclose(f));
                        if(!captures){
                            f=fopen("gate.q2","wbx");
                            GGML_ASSERT(f && fwrite(src0_row,nb01,2304,f)==2304 && !fclose(f));
                        }
                        captures++;
                    }
                }
'''+k)
Path('capture_build.py').write_text(a)
b=(src/'bench.cpp').read_text().replace('(index?"HCCH":"CHHC")','"H"')
Path('capture_bench.cpp').write_text(b)
