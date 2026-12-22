# SPDX-License-Identifier: AGPL-3.0-only
"""Specialize the existing small-model harness in a disposable tree."""
import runpy
from pathlib import Path
src=Path(__file__).resolve().parent
runpy.run_path(str(src/'small.py'))
def edit(a,b):
    global s
    if s.count(a)!=1:raise ValueError(a)
    s=s.replace(a,b)
p=src/'stream_build.py'
s=p.read_text()
edit('mode!=3','mode<3')
start=s.index('        if(nb%2)return false;')
end=s.index('    if(!ith && seen.insert',start)
s=s[:start]+'''        auto a=static_cast<const block_q8_0*>(params->wdata);
        bool ran=traffic::apply(w,ith,nth,mode,nb,n,a,static_cast<float*>(op->data));
        if(!ith && ran)hits++;
        return ran;
    }
'''+s[end:]
edit("p.write_text(s)\np=src/'arm_build.py'",'''s=edit(s,'extern "C" bool rk_arm_mapped(const ggml_compute_params*,ggml_tensor*);',(base/'traffic.hpp').read_text())
p.write_text(s)
p=src/'arm_build.py' ''')
p.write_text(s)
p=src/'stream.cpp'
s=p.read_text()
edit('bool hybrid=mode>=3 || mode==1;', 'bool hybrid=mode==1;')
edit('select(mode==2?3:0);','select(mode>=2 && mode<=4?mode+1:0);')
start=s.index('        check(jobs==')
end=s.index('        printf("tiles',start)
s=s[:start]+r'''        check(jobs==(mode==1?steps*pairs:0) && !disabled && !uploads,"coverage");
        int count=hits();
        check(count==int(mode==2 || mode==3)*int(steps*pairs*3),"products");
        auto stats=reinterpret_cast<void (*)(size_t*)>(dlsym(RTLD_DEFAULT,"rk_bytes"));
        size_t v[4]{};
        check(stats,"stats");stats(v);
        check(v[3]==(mode==4?steps*pairs*12:0),"fallback");
        if(mode==2 || mode==3)check(v[0]==pairs*12,"banks");
        printf("payload %zu %zu %zu %zu\n",v[0],v[1],v[2],v[3]);
'''+s[end:]
edit('modes={0,1,2,7,3,6,8}','modes={0,1,2,3}')
p.write_text(s)
