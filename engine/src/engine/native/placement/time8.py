# SPDX-License-Identifier: AGPL-3.0-only
"""Build a fixed-shape timing probe after digit_chain.py in a fresh directory."""
from pathlib import Path


def edit(name, *pairs):
    p = Path(name)
    s = p.read_text()
    for old, new in pairs:
        if s.count(old) != 1:
            raise ValueError(old)
        s = s.replace(old, new)
    p.write_text(s)


# Only six products are generated for D. They already occupy slots 0..5.
edit('mixed.h',
     ('for(int i=0;i<18;i++){\n        if(t[i]', 'for(int i=0;i<6;i++){\n        if(t[i]'),
     ('first=6*(step%3)', 'first=0'),
     ('for(int i=0;i<18;i++){\n            uint64_t tmp', 'for(int i=0;i<6;i++){\n            uint64_t tmp'))
edit('planes.c',
     ('#include "digit_chain.h"', '#define INK_RADIX8 1\n#include "digit_chain.h"\n#include "mixed.h"'),
     ('const size_t slots = (size_t)', "const size_t slots = ink_mode=='D'?18:(size_t)"),
     ("const int chained=ink_mode=='C'||ink_mode=='F';", """const int dpu=ink_mode=='D';
    const int chained=dpu || ink_mode=='C' || ink_mode=='S';"""),
     ('if(chained && (nMt*nNt*nKt!=18', "if(!chained || (nMt*nNt*nKt!=(ink_mode=='C'?18:6)"),
     ('rkt_chain_seal(chained, &w->regcmd, nb, tasks[0].regcmd_count);',
      '''const int commands=dpu?18:nb;
                    if(dpu){
                        if(nb!=6 || mix_pack(&w->regcmd,&w->out_all,tasks,0)){
                            t->ret=-1;return NULL;
                        }
                    }else rkt_chain_seal(chained, &w->regcmd, nb, tasks[0].regcmd_count);'''),
     ('if(chained && rkt_chain_verify', 'if(!dpu && rkt_chain_verify'),
     ('w->submit_dt, tasks, nb,', 'w->submit_dt, tasks, commands,'))
edit('w8-ledger.c', ("(ink_mode=='C'||ink_mode=='F')", "(ink_mode=='C'||ink_mode=='D'||ink_mode=='S')"))
edit('accumulate.inc',
     ('z%16', 'z%8'), ('z/16', 'z/8'), ('+16*lo[index+span]', '+8*lo[index+span]'),
     ("ink_mode=='E'?vld1q_s32(src+((7*b+6)*stripe", "ink_mode=='D'?vld1q_s32(src+((4*(u/2)+9)*stripe"),
     ('vld1q_s32(lo+stripe*P),4', 'vld1q_s32(lo+stripe*P),3'),
     ("if(ink_mode=='E'){", "if(ink_mode=='D'){"),
     ('require(batch==9,"digit batch");', 'require(batch==3,"digit batch");'),
     ('folded(63*stripe*P)', 'folded(18*stripe*P)'))
edit('digit_check.inc', ('four doublings', 'three doublings'), ('b<9','b<3'),
     ('i<4','i<3'), ('7*b+6','4*b+9'))
p = Path('bundled.cpp')
s = p.read_text()
a = s.index('    Fold single(')
b = s.index('    uint64_t counts[2]{};', a)
p.write_text(s[:a]+'''    std::vector<int32_t> part(plane*8);
    ink_mode='S';
    Fold triple(3,a,live);
    ink_mode='C';
    Fold all(9,a,live);
    constexpr uint64_t submissions=711,tasks=9234;
#include "time8.inc"
'''+s[b:])
edit('bundled.cpp', ('int ink_chain_check();', 'int ink_chain_check();\nint mix_check();'),
     ('    Gate clock_probe(n);', ''), ('#include "time8.inc"', '#include "time8.inc"\n#else\n#error requires INK_ACCUMULATE\n#endif'))
