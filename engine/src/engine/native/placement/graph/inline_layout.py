# SPDX-License-Identifier: AGPL-3.0-only
"""Put the same FP16 or delta scale record next to each 256-byte panel."""
import runpy
from pathlib import Path
src=Path(__file__).resolve().parent
p=src/'traffic.hpp'
if any((d/'.git').exists() for d in src.parents):
    raise ValueError('use a fresh scratch copy')
s=p.read_text()
def edit(a,b):
    global s
    if s.count(a)!=1:raise ValueError(a)
    s=s.replace(a,b)
edit('struct Bank {','''template<class T> struct Record {
    T scale;
    int8_t q[2][4][32];
};
static_assert(sizeof(Record<Delta>)==270 && sizeof(Record<Wide>)==272,"no padding");
struct Bank {''')
edit('    std::vector<Codes> codes;\n    std::vector<Wide> wide,esc;\n    std::vector<Delta> delta;', '''    std::vector<Record<Wide>> wide;
    std::vector<Record<Delta>> delta;
    std::vector<Wide> esc;''')
edit('auto &d=delta[i];\n        if','auto &d=delta[i].scale;\n        if')
edit('codes.resize(count);','')
edit('auto &s=wide[i];','auto &s=wide[i].scale;')
edit('memcpy(codes[i].q[p][j],b.qs,32);','''memcpy(wide[i].q[p][j],b.qs,32);
                memcpy(delta[i].q[p][j],b.qs,32);''')
edit('auto &d=delta[i];','auto &d=delta[i].scale;')
edit('int(codes.size())','int(wide.size())')
edit('wide[i+g].data()', 'wide[i+g].scale.data()')
edit('auto q=codes[i+g].q[p][j];','auto q=compact?delta[i+g].q[p][j]:wide[i+g].q[p][j];')
edit('item.second.codes.size()', 'item.second.wide.size()')
p.write_text(s)
runpy.run_path(str(src/'observe.py'))
