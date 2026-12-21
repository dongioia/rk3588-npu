# SPDX-License-Identifier: AGPL-3.0-only
"""Specialize the pinned bundle.py output in a fresh benchmark directory."""
from pathlib import Path

def edit(name, *pairs):
    p=Path(name)
    s=p.read_text()
    for before,after in pairs:
        if s.count(before)!=1: raise ValueError(before)
        s=s.replace(before,after)
    p.write_text(s)

edit('planes.c',
 ('#define I8_CBUF_BANK', '#include "digit_chain.h"\n#define I8_CBUF_BANK'),
 ('const int chained = 0;', """const int chained=ink_mode=='C'||ink_mode=='F';
    if(chained && (nMt*nNt*nKt!=18 || M!=112 || Kt!=256 || nsub!=768 ||
       w->out_slot!=digit_cells || !gw || !direct)){t->ret=-1;return NULL;}"""),
 ('rkt_chain_seal(chained, &w->regcmd, nb, tasks[0].regcmd_count);',
  """rkt_chain_seal(chained, &w->regcmd, nb, tasks[0].regcmd_count);
                    if(chained && rkt_chain_verify(&w->regcmd,tasks,nb)){
                        t->ret=-1;return NULL;
                    }"""),
 ('in_h, 3, out_h, 1, 0)', 'in_h, 3, out_h, 1, chained)'),
 ('if ((t->ret = rocket_bo_prep(fd, &w->out_all,',
  """const double wait_start=rki_now_ms();
                    if ((t->ret = rocket_bo_prep(fd, &w->out_all,"""),
 ('if (prof) { t_wait +=', """if(rki_now_ms()-wait_start>=450.0){t->ret=-1;return NULL;}
                    if (prof) { t_wait +="""))

edit('w8-ledger.c',('if(flags!=0)return -1;', """extern int ink_mode;
    if(flags!=(uint32_t)(ink_mode=='C'||ink_mode=='F') ||
       count!=(ink_mode=='S'?6:18))return -1;"""))

edit('bundled.cpp',
 ('extern "C" {','extern "C" {\nint ink_mode=0;\nint ink_chain_check();'),
 ('#include "accumulate.inc"', '#include "digit_check.inc"\n#include "accumulate.inc"'),
 ('ggml_cpu_init();', 'require(ink_chain_check()==0,"PC links");\n    ggml_cpu_init();'),
 ('submissions=858,tasks=4914','submissions=198,tasks=2160'),
 ('"ABDSL","LSDBA"','"ASLC","CLSA"'),
 ('for(int round=0;round<(live?13:2);round++){',"""if(!live){
        // No mixed PC submission. Only emulate the EW arithmetic.
        ink_mode='E';
        check(all.run(a,false,part.data()));
        std::cout<<"checked CPU EW"<<std::endl;
    }
    for(int round=0;round<(live?13:2);round++){"""),
 ('auto t=Clock::now();','ink_mode=m;\n            double cpu=cpu_ms();\n            auto t=Clock::now();'),
 ('double elapsed=ms(t);','require(!all.disabled && !triple.disabled,"unexpected fallback");double elapsed=ms(t);\n            cpu=cpu_ms()-cpu;'),
 ('<<m<<" "<<elapsed<<std::endl;', '<<m<<" "<<elapsed<<" "<<cpu<<std::endl;'),
 ('uint64_t counts[2]{};',"""// Reject one completed result, then stay on the CPU.
    ink_mode='F';
    check(all.run(a,live,part.data()));
    require(all.disabled,"fallback");
    check(all.run(a,live,part.data()));
    std::cout<<"checked CPU recovery"<<std::endl;
    uint64_t counts[2]{};"""))

edit('accumulate.inc',
 ('Device dev;', 'Device dev;\n    bool disabled=false;'),
 ('if(!prepared){','''if(disabled)return a.run(false,true,nullptr,true);
        if(!prepared){'''),
 ('if(live)require(!ink_planes(dev.ctx,2*batch,x.data(),scratch,dev.packs[base],1),"accumulate");',
  '''if(live){
                if(ink_planes(dev.ctx,2*batch,x.data(),scratch,dev.packs[base],1)){
                    disabled=true;
                    return a.run(false,true,nullptr,true);
                }
            }'''),
 ('else simulate(base);','''else simulate(base);
            if(ink_mode=='F'){
                disabled=true;
                std::fill(a.result.begin(),a.result.end(),NAN);
                return a.run(false,true,nullptr,true);
            }'''),
 ('auto q=vaddq_s32(vld1q_s32(lo),vshlq_n_s32(vld1q_s32(lo+stripe*P),4));',
 '''auto q=ink_mode=='E'?vld1q_s32(src+((7*b+6)*stripe+j-first)*P+i*4):
                       vaddq_s32(vld1q_s32(lo),vshlq_n_s32(vld1q_s32(lo+stripe*P),4));'''),
 ('ink_reduce(r,r*stripe,2*batch,dst);','''if(ink_mode=='E'){
                require(batch==9,"digit batch");
                std::vector<int32_t> folded(63*stripe*P);
                digit_reference(dst,folded.data());
                ink_reduce(r,r*stripe,2*batch,folded.data());
            }else ink_reduce(r,r*stripe,2*batch,dst);'''))
