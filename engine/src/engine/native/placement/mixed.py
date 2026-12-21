# SPDX-License-Identifier: AGPL-3.0-only
"""Specialize the product probe only in an isolated build directory."""
from pathlib import Path
import sys

if sys.argv[1:] not in ([], ['0'], ['1']):
    raise ValueError('expected base-8 switch 0 or 1')
balanced = sys.argv[1:] == ['1']
prefix = '#define INK_RADIX8 1\n' if balanced else ''



def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


p = Path('planes.c')
s = replace(p.read_text(), '#include "digit_chain.h"',
            '#include "digit_chain.h"\n#include "mixed.h"')
s = replace(s, 'rkt_chain_seal(chained, &w->regcmd, nb, tasks[0].regcmd_count);',
            '''if(!chained || nb!=18 || w->out_all.size<18*digit_cells*4 ||
                       mix_pack(&w->regcmd,&w->out_all,tasks,mix_step)){
                        t->ret=-1;return NULL;
                    }
                    if((t->ret=rocket_bo_prep(fd,&w->out_all,1,rocket_fanout_wait_ns())))return NULL;
                    memset(w->out_all.ptr,0xa5,18*digit_cells*4);
                    if((t->ret=rocket_bo_fini(fd,&w->out_all)))return NULL;''')
s = replace(s, 'if(ink_native)ink_reduce(t->idx,w->n0,nb,ob);',
            '''extern int mix_result(int,const int32_t *);
                        if(!ink_native || mix_result(w->n0,ob)){t->ret=-1;return NULL;}''')
p.write_text(prefix + s)
p = Path('accumulate.inc')
s = replace(p.read_text(), "auto q=ink_mode=='E'?",
            """auto q=ink_mode=='M'?vld1q_s32(src+(b*stripe+j-first)*P+i*4):
                       ink_mode=='E'?""")
s = replace(s, 'auto lo=src+(u*stripe+j-first)*P+i*4;',
            "auto lo=src+((ink_mode=='M'?b:u)*stripe+j-first)*P+i*4;")
if balanced:
    for old, new in [('z%16', 'z%8'), ('z/16', 'z/8'),
                     ('+16*lo[index+span]', '+8*lo[index+span]'),
                     ('vld1q_s32(lo+stripe*P),4', 'vld1q_s32(lo+stripe*P),3')]:
        s = replace(s, old, new)
    # Keep the host-only EW control's sparse output slots.
    ref = Path('digit_check.inc')
    ref.write_text(replace(ref.read_text(), 'i<4', 'i<3').replace('four doublings', 'three doublings'))
p.write_text(s)
p = Path('bundled.cpp')
s = replace(p.read_text(), '#include "accumulate.inc"',
            '#include "accumulate.inc"\n#include "mixed.inc"')
s = replace(s, 'const char *order[]={"C","C"};', '')
a = s.index('    for(int round=0;round<(live?5:2);round++){')
b = s.index('    uint64_t counts[2]{};', a)
s = s[:a] + '''    require(!mix_check(),"mixed links");
    Fold reference(9,a,false);
    ink_mode='C';
    check(reference.run(a,false,part.data()));
    oracle=reference.cube.data();
    folded.resize(9*plane);
    std::vector<int32_t> trial(live?0:18*P*stripe);
    for(mix_step=0;mix_step<6;mix_step++){
        std::cout<<"enter "<<mix_step<<std::endl;
#ifdef INK_RADIX8
        if(mix_step%3==0){
            for(auto &bits:complete)bits=0;
            std::fill(folded.begin(),folded.end(),INT32_MIN);
            ink_mode='C';
        }
        // The guard releases one step only after checking the preceding IRQs.
        if(live)require(std::cin.get()=='0'+mix_step,"guard release");
#endif
        if(live){
            all.run(a,true,part.data());
            if(all.disabled){
                check(all.run(a,true,part.data()));
                require(false,"mixed STOP, CPU fallback");
            }
        }else{
            for(int r=0;r<3;r++){
                require(!mix_verify(r*stripe,trial.data(),trial.data()),"host planes");
                if(mix_step==1 && r==0){
                    trial[8*P*stripe]^=1;
                    require(mix_result(0,trial.data())!=0,"negative EW");
                }
            }
        }
#ifdef INK_RADIX8
        unsigned mask=(1u<<(3*(mix_step%3+1)))-1;
#else
        unsigned mask=(1u<<std::min(9,2*mix_step))-1;
#endif
        for(auto bits:complete)require(bits==mask,"block coverage");
#ifdef INK_RADIX8
        if(mix_step%3==2){
#else
        if(mix_step==0 || mix_step==5){
#endif
            std::fill(a.result.begin(),a.result.end(),NAN);
            ink_mode=mix_step?'M':'C';
            for(int r=0;r<3;r++)
                reduce_digits(a,r*stripe,18,mix_step?folded.data()+r*9*stripe*P:oracle+r*18*stripe*P);
            check(a.result.data());
        }
        std::cout<<"verified "<<mix_step<<" mask "<<mask<<std::endl;
    }
#ifdef INK_RADIX8
    // Reject a damaged copy of the second completed projection.
    a.result[0]=NAN;
    all.disabled=memcmp(a.result.data(),n.expected.data(),n.expected.size()*4)!=0;
    require(all.disabled,"rejection");
    check(all.run(a,live,part.data()));
    std::cout<<"checked rejected projection"<<std::endl;
#else
    all.disabled=true;
#endif
    std::fill(a.result.begin(),a.result.end(),NAN);
    check(all.run(a,live,part.data()));
    std::cout<<"checked CPU recovery"<<std::endl;
''' + s[b:]
p.write_text(prefix + s)
