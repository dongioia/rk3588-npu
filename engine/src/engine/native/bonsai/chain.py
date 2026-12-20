# SPDX-License-Identifier: AGPL-3.0-only
"""Adapt the generated gate provider and a private copy of the test ledger."""
from pathlib import Path
import sys

def replace(s,old,new):
    if s.count(old)!=1:
        raise ValueError(old)
    return s.replace(old,new)

p=Path('planes.c')
s=p.read_text()
s='extern int chain_enabled, chain_profile;\nextern void chain_stamp(int,int);\n'+s
s=replace(s,'const int chained = 0;', 'const int chained = chain_enabled;')
start='if (rkt_chain_pack(chained,'
s=replace(s,start,'''if(nb && p.task_count!=tasks[0].regcmd_count){t->ret=-1;return NULL;}
                '''+start)
seal='rkt_chain_seal(chained, &w->regcmd, nb, tasks[0].regcmd_count);'
s=replace(s,seal,seal+'''
                    if(nb!=8 || (chained && rkt_chain_verify(&w->regcmd,tasks,nb))){
                        t->ret=-1;return NULL;
                    }''')
s=replace(s,'in_h, 3, out_h, 1, 0)', 'in_h, 3, out_h, 1, chained)')
for i,anchor in enumerate(('if ((t->ret = rocket_submit_tasks_pre(fd, w->submit_dt, tasks, nb,',
                           'if (prof) { t_submit += rki_now_ms() - t0;',
                           'if (prof) { t_wait += rki_now_ms() - t0;')):
    s=replace(s,anchor,f'if(chain_profile)chain_stamp(t->idx,{i});\n                    '+anchor)
p.write_text(s)
ledger=Path(sys.argv[1]).read_text()
ledger=replace(ledger,'if(flags!=0)return -1;', '''extern int chain_enabled;
    if(count!=8 || flags>1 || flags!=(uint32_t)chain_enabled)return -1;''')
with Path('chain-ledger.c').open('x') as out:
    out.write(ledger)
