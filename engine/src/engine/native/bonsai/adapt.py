# SPDX-License-Identifier: AGPL-3.0-only
"""Build a private GGML CPU backend from an existing Ninja build."""
import json,shlex,subprocess as sp,sys
from pathlib import Path
build=Path(sys.argv[1]).resolve()
entry,=[x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('/ggml-cpu/ggml-cpu.c')]
src=Path(entry['file'])
s=src.read_text()
key='static const struct ggml_type_traits_cpu type_traits_cpu'
pos=s.index('[GGML_TYPE_Q2_0]')
anchor=s.rfind('static ',0,pos)
assert 'type_traits_cpu' in s[anchor:pos]
s=s[:anchor]+Path(__file__).with_name("ternary.inc").read_text()+'\n'+s[anchor:]
key='.vec_dot                  = ggml_vec_dot_q2_0_q8_0,'
assert s.count(key)==1
s=s.replace(key,'.vec_dot                  = tb_dot,')
# Restrict four-token reuse to the plain 2D F32 output path.
key='                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0_split && ir0 < ir0_end_split; ++ir0) {'
assert s.count(key)==1
s=s.replace(key,"""
                if (tb_enabled && src0->type==GGML_TYPE_Q2_0 && num_rows_per_vec_dot==1 &&
                    dst->type==GGML_TYPE_F32 && nb0==sizeof(float) && nb1%sizeof(float)==0 &&
                    ne12==1 && ne13==1 && ir1+4<=ir1_end && ir1+4<=iir1+blck_1) {
                    GGML_ASSERT(ne00%64==0);
                    for(int64_t ch=iir0;ch<MIN(iir0+blck_0_split,ir0_end_split);ch++)
                        tb_rows(ne00,4,(float *)dst_col+ch,nb1/sizeof(float),
                            (const block_q2_0 *)(src0_row+ch*nb01),src1_col,src1_col_stride);
                    ir1+=3;
                    continue;
                }
"""+key)
patched=Path('ternary.c').absolute()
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
