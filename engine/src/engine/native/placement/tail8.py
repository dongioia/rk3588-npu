# SPDX-License-Identifier: AGPL-3.0-only
"""Add wall-clock boundaries to the benchmark copy of the pinned provider."""
from pathlib import Path


def insert(file, pairs):
    path = Path(file)
    text = path.read_text()
    for before, after in pairs:
        if text.count(before) != 1:
            raise ValueError(before)
        text = text.replace(before, after)
    path.write_text(text)


insert('planes.c', [
    ('if ((t->ret = rocket_submit_tasks_pre(',
     'extern void tail_mark(int,int);\n                    tail_mark(t->idx,0);\n'
     '                    if ((t->ret = rocket_submit_tasks_pre('),
    ('if (prof) { t_submit +=', 'tail_mark(t->idx,1);\n                    if (prof) { t_submit +='),
    ('if ((t->ret = rocket_bo_prep(fd, &w->out_all,',
     'tail_mark(t->idx,2);\n                    if ((t->ret = rocket_bo_prep(fd, &w->out_all,'),
    ('if(rki_now_ms()-wait_start', 'tail_mark(t->idx,3);\n                    if(rki_now_ms()-wait_start'),
    ('if(ink_native)ink_reduce(t->idx,w->n0,nb,ob);',
     'tail_mark(t->idx,4);\n                        if(ink_native)ink_reduce(t->idx,w->n0,nb,ob);\n'
     '                        tail_mark(t->idx,5);')])
insert('accumulate.inc', [
    ('start_group=8*base;', 'start_group=8*base;\n            tail_mark(3,0);'),
    ('else simulate(base);', 'else simulate(base);\n            tail_mark(3,1);')])
insert('parallel8.cpp', [('#define INK_CONCURRENT',
                          '#define INK_TAIL8\nextern "C" void tail_mark(int,int);\n#define INK_CONCURRENT')])
