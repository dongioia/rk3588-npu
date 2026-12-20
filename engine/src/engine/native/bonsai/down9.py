# SPDX-License-Identifier: AGPL-3.0-only
"""Extend the resident split to the 31 full-width down projections."""
from pathlib import Path
import runpy

change = runpy.run_path(str(Path(__file__).with_name('ops9.py')))['change']

def clone(src, dst, edits):
    s = Path(src).read_text()
    for a,b in edits:
        assert a in s, a
        s = s.replace(a,b)
    Path(dst).write_text(s)

clone('four.comp','down.comp',[('128*9','384*9'),('b<64','b<192')])
clone('four_queue.inc','down_queue.inc',[
    ('four_spv','down_spv'), ('slots=63','slots=32'),
    ('6144ULL*64','2048ULL*192'), ('cols==6144','cols==2048'), ('groups==128','groups==384')])
clone('half9.inc','down9.inc',[
    ('namespace half9','namespace down9'), ('four_queue','down_queue'), ('four_spv','down_spv'),
    ('128,cols,128','128,cols,384'), ('slot<=62','slot<=31'), ('64*5*cols','192*5*cols'),
    ('b<64','b<192'), ('j*64+b','j*192+b'), ('rows*128','rows*384')])

p=Path('panel_build.py')
patch=r'''
s=s.replace("tb_enabled==4?(ne01/128)*64:ne01","(ne01/128)*64")
i=s.index("    if ((tb_enabled>=3 && tb_enabled<=5)")
j=s.index("        return;\n    }",i)+len("        return;\n    }")
hook=s[i:j]
for old,new in [
    ('(tb_enabled>=3 && tb_enabled<=5)','(tb_enabled==5 || tb_enabled==6)'),
    ('ne00==4096 && ne10==4096','ne00==12288 && ne10==12288'),
    ('(ne11==32 || ne11==64 || ne11==128)','ne11==64'),
    ('ne01>=2304 && ne01<=32768','ne01==4096'),
    ('(strstr(src0->name,".ffn_gate.weight") || strstr(src0->name,".ffn_up.weight"))',
     'strstr(src0->name,".ffn_down.weight")'),
    ('stride=128*','stride=384*'), ('tb_fast(4096,','tb_fast(12288,'),
    ('w+ch*64','w+ch*192'), ('tb_queue(0,0,','tb_queue(0,4096,')]:
    assert hook.count(old)==1,old
    hook=hook.replace(old,new)
verify="""
        if(tb_enabled==6){
            for(int ch=ith;ch<cols;ch+=nth)for(int r=0;r<ne11;r+=4){
                float ref[4];
                tb_fast(12288,4,ref,1,w+ch*192,q+r*stride,stride);
                for(int t=0;t<4;t++)
                    GGML_ASSERT(!memcmp(ref+t,(float*)dst->data+(r+t)*ne01+ch,sizeof(float)));
            }
            ggml_barrier(params->threadpool);
        }
"""
anchor='        ggml_compute_forward_mul_mat_scale'
assert hook.count(anchor)==1
hook=hook.replace(anchor,verify+anchor)
s=s.replace("tb_enabled<=5","tb_enabled<=6")
s=s[:i]+hook+'\n'+s[i:]
'''
p.write_text(change(p.read_text(),'patched=Path',patch+'\npatched=Path'))

p=Path('panel_bench.cpp')
s=change(p.read_text(),'#include "half9.inc"','#include "half9.inc"\n#include "down9.inc"')
s=change(s,'    if(!cols){','''    if(stride==4096){
        check(rows==64 && (cols==2048 || !cols),"down shape");
        if(cols)down9::run(cols,stride,w,x,out);
        else{
            auto &a=down9::profile;
            auto now=down9::stamp();
            a.barrier+=now-a.mark;
            a.all+=now-a.begin;
            ++a.ends;
        }
        return;
    }
    if(!cols){''')
s=change(s,'?"TR":"RT"','?"DR":"RD"')
s=change(s,' int policy=4;',''' int policy=c=='D'?(round?5:6):4;
 down9::resident=true;
 down9::rows=64;
 down9::profile={};
 down9::visited=down9::calls=0;''')
s=change(s,' check(!half9::calls,"CPU decode");',''' check(!half9::calls,"CPU decode");
 const auto &d=down9::profile;
 check(d.ends==(c=='D'?31:0) && down9::calls==size_t(d.ends),"down calls");
 check(down9::visited==(c=='D'?((1ULL<<32)-2):0),"down coverage");
 cout<<"down "<<d.ends<<" "<<d.launch<<" "<<d.suffix<<" "<<d.wait<<" "
     <<d.output<<" "<<d.barrier<<" "<<d.all<<endl;''')
s=change(s,' half9::queue.reset();',''' check(down9::initialized==((1ULL<<32)-2),"down bank");
 cout<<"downbank "<<down9::width<<" "<<down9::slots.size()<<" "<<down9::direct_ms<<endl;
 down9::queue.reset();
 half9::queue.reset();''')
p.write_text(s)
