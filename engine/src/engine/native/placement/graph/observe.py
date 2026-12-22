# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import runpy
src=Path(__file__).resolve().parent
runpy.run_path(str(src/'traffic.py'))
p=src/'stream.cpp'
s=p.read_text()
def edit(a,b):
    global s
    if s.count(a)!=1:raise ValueError(a)
    s=s.replace(a,b)
edit('#include <fstream>','#include <fstream>\n#include "refills.hpp"')
edit('    setbuf(stdout,nullptr);','''    setbuf(stdout,nullptr);
    Counter l1("l1d_cache_refill",3),l2("l2d_cache_refill",23);''')
edit('        Time decode{};', '''        Time decode{};
        l1.start=l1.sample();l2.start=l2.sample();''')
edit('        auto total=Time::now()-t;',r'''        auto total=Time::now()-t;
        auto d2=l2.finish(),d1=l1.finish();
        printf("refill %d %d %d %lu %lu\n",i,mode,r,d1,d2);''')
p.write_text(s)
