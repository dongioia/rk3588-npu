# SPDX-License-Identifier: AGPL-3.0-only
"""After products.py, use 18-task probes around 17-task product chains."""
from pathlib import Path


def edit(name, *changes):
    p = Path(name)
    s = p.read_text()
    for before, after in changes:
        if s.count(before) != 1:
            raise ValueError(before)
        s = s.replace(before, after)
    p.write_text(s)


# Each worker still builds the original eighteen products. Seal the
# prefix, bound the submission and poison every destination before use.
edit('planes.c',
     ("ink_mode=='C'||ink_mode=='F'", "ink_mode=='C'||ink_mode=='F'||ink_mode=='O'"),
     ('rkt_chain_seal(chained, &w->regcmd, nb, tasks[0].regcmd_count);',
      """const int sent=ink_mode=='O'?17:18;
                    if(!chained || nb!=18 || w->out_all.size<18*digit_cells*sizeof(int32_t)){
                        t->ret=-1;return NULL;
                    }
                    if((t->ret=rocket_bo_prep(fd,&w->out_all,1,rocket_fanout_wait_ns())))return NULL;
                    memset(w->out_all.ptr,0xa5,18*digit_cells*sizeof(int32_t));
                    if((t->ret=rocket_bo_fini(fd,&w->out_all)))return NULL;
                    rkt_chain_seal(chained, &w->regcmd, sent, tasks[0].regcmd_count);"""),
     ('rkt_chain_verify(&w->regcmd,tasks,nb)', 'rkt_chain_verify(&w->regcmd,tasks,sent)'),
     ('w->submit_dt, tasks, nb,', 'w->submit_dt, tasks, sent,'),
     ('if(ink_native)ink_reduce(t->idx,w->n0,nb,ob);',
      """extern int parity_reduce(int,int,int,const int32_t *);
                        if(!ink_native || parity_reduce(t->idx,w->n0,sent,ob)){
                            t->ret=-1;return NULL;
                        }"""))

edit('w8-ledger.c',
     ("""if(flags!=(uint32_t)(ink_mode=='C'||ink_mode=='F') ||
       count!=(ink_mode=='S'?6:18))return -1;""",
      """if(flags!=1 || count!=(ink_mode=='O'?17u:18u))return -1;"""))

edit('bundled.cpp',
     ('#include "accumulate.inc"', '''#include "accumulate.inc"
static const int32_t *oracle;
static std::vector<int32_t> joined;
extern "C" int parity_reduce(int idx,int first,int sent,const int32_t *src){
    constexpr int cells=P*stripe;
    if(!oracle || first<0 || first>=H || first%stripe || (sent!=17 && sent!=18))return -1;
    const auto offset=first*18*P;
    const auto ref=oracle+offset;
    if(memcmp(src,ref,sent*cells*sizeof(int32_t)))return -1;
    if(sent==17){
        for(int i=17*cells;i<18*cells;i++)if(uint32_t(src[i])!=0xa5a5a5a5u)return -1;
        // Only the omitted high digit comes from the CPU oracle.
        auto dst=joined.data()+offset;
        memcpy(dst,src,17*cells*sizeof(int32_t));
        memcpy(dst+17*cells,ref+17*cells,cells*sizeof(int32_t));
        src=dst;
    }
    ink_reduce(idx,first,18,src);
    return 0;
}'''),
     ('submissions=18,tasks=324','submissions=30,tasks=528'),
     ('for(int round=0;round<(live?5:2);round++){',
      '''Fold reference(9,a,false);
    ink_mode='C';
    check(reference.run(a,false,part.data()));
    oracle=reference.cube.data();
    joined.resize(18*plane);
    if(!live){
        constexpr int cells=P*stripe;
        std::vector<int32_t> trial(oracle,oracle+18*cells);
        require(!parity_reduce(0,0,18,trial.data()),"even");
        memset(trial.data()+17*cells,0xa5,cells*sizeof(int32_t));
        require(!parity_reduce(0,0,17,trial.data()),"odd");
        trial[0]^=1;
        require(parity_reduce(0,0,17,trial.data())!=0,"wrong plane");
        trial[0]^=1;trial.back()^=1;
        require(parity_reduce(0,0,17,trial.data())!=0,"overrun");
        std::cout<<"checked parity controls"<<std::endl;
    }
    for(int round=0;round<(live?9:2);round++){'''),
     ('for(char m:std::string(order[round%2])){',
      """for(char m:std::string(1,"CCOCOOCOC"[round])){"""),
     ('const char *order[]={"C","C"};', ''))
