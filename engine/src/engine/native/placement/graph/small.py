# SPDX-License-Identifier: AGPL-3.0-only
"""Specialize a disposable copy of the T5.46 qualification sources."""
from pathlib import Path
src=Path(__file__).resolve().parent
if (src/'hook.inc').read_text().find('k!=1536 && k!=2304')<0:
    raise ValueError('need fresh T5.46 sources')
if (src/'../../../..'/'Cargo.toml').exists() or any((p/'.git').exists() for p in src.parents):
    raise ValueError('use a fresh scratch copy outside the checkout')
def change(old,new):
    global s
    if s.count(old)!=1:raise ValueError(old)
    s=s.replace(old,new)
p=src/'hook.inc'
s=p.read_text()
s=s[:s.index('    if(k!=1536')]+'''    if(!((k==576 && n==1536) || (k==960 && n==2560) || (k==896 && n==4864)))return false;
    const char *a=".ffn_gate.weight", *b=".ffn_up.weight";
'''+s[s.index('    if(!candidate(d,x,n,a))'):]
p.write_text(s)
p=src/'dot_compact.comp'
s=p.read_text()
change('g<80','g<(x.length()-1)/9')
change('160+g/8','2*((x.length()-1)/9)+g/8')
p.write_text(s)
p=src/'dot.cpp'
s=p.read_text()
change('#include "split.inc"','#include "small.inc"')
p.write_text(s)
p=src/'stream.cpp'
s=p.read_text()
change('    bool extended=argc==5;', '    check(small,"dense model");\n    bool extended=argc==5;')
change('two_workers=mode==6 || (extended && mode>=4);','mode_id=mode;two_workers=mode==6 || mode==8;')
change('bool hybrid=mode>=3;','bool hybrid=mode>=3 || mode==1;')
change('measure(mode==1?1:mode==2?2:0,','measure(0,')
change('unsigned pairs=label=="gemma"?34:56;', 'unsigned pairs=label=="smol135"?30:label=="smol360"?32:24;')
change('(mode==3 || mode==6)?steps*pairs','(hybrid && mode!=4 && mode!=5)?steps*pairs')
change('mode==3 && !r && !i?pairs:0','!r && !i ? (mode==7?2*pairs:(mode==3 || mode==8)?pairs:0) : 0')
change('(mode==2 && gpu)?count>=steps:mode==2 || !count','mode==2?count>=steps:!count')
s=s[:s.index('    std::vector<int> modes=')]+'''    std::vector<int> modes={0,1,2,7,3,6,8};
    for(int i:{0,1})for(int m:modes)run(i,m,0);
    run(0,4,0);run(1,5,0);
    disabled=false;
    int paths=modes.size();
    for(int r=1;r<=3;r++)for(int i:{0,1})for(int j=0;j<paths;j++)
        run(i,modes[(r-1+(i?paths-1-j:j))%paths],r);
'''+s[s.index('    banks.clear();'):]
p.write_text(s)
p=src/'stream.sh'
s=p.read_text()
change('g++ -O3','g++ -ffp-contract=off -O3')
p.write_text(s)
