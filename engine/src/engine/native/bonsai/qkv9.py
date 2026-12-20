# SPDX-License-Identifier: AGPL-3.0-only
"""Compare D against D plus half of each 8192-column QKV or Q."""
from pathlib import Path
import runpy

base = runpy.run_path(str(Path(__file__).with_name('down9.py')))
clone, change = base['clone'], base['change']
# K and the four-row shader match gate/up. Only the output width changes.
clone('four_queue.inc','qkv_queue.inc',[
    ('slots=63','slots=33'), ('6144ULL','4096ULL'), ('cols==6144','cols==4096')])
clone('half9.inc','qkv9.inc',[
    ('namespace half9','namespace qkv9'), ('#include "four_spv.h"',''),
    ('four_queue','qkv_queue'), ('slot<=62','slot<=32')])

p=Path('panel_build.py')
patch=r'''
# Modes 5/6 run D and 7/8 add QKV or Q. Even modes verify GPU output.
s=s.replace("tb_enabled<=6","tb_enabled<=8")
s=s.replace("(tb_enabled==5 || tb_enabled==6)","(tb_enabled>=5 && tb_enabled<=8)")
s=s.replace("if(tb_enabled==6){","if(tb_enabled==6 || tb_enabled==8){")
qhook=hook
for old,new in [
    ('(tb_enabled==5 || tb_enabled==6)','(tb_enabled==7 || tb_enabled==8)'),
    ('if(tb_enabled==6){','if(tb_enabled==8){'),
    ('ne01==4096','ne01==8192'), ('12288','4096'),
    ('strstr(src0->name,".ffn_down.weight")',
     '(strstr(src0->name,".attn_qkv.weight") || strstr(src0->name,".attn_q.weight"))'),
    ('stride=384*','stride=128*'), ('w+ch*192','w+ch*64'),
    ('tb_queue(0,4096,','tb_queue(0,8192,')]:
    assert old in qhook,old
    qhook=qhook.replace(old,new)
i=s.index('    if ((tb_enabled>=5 && tb_enabled<=8)')
s=s[:i]+qhook+'\n'+s[i:]
'''
p.write_text(change(p.read_text(),'patched=Path',patch+'\npatched=Path'))
p=Path('panel_bench.cpp')
s=change(p.read_text(),'#include "down9.inc"','#include "down9.inc"\n#include "qkv9.inc"')
i=s.index('    if(stride==4096){')
j=s.index('    if(!cols){',i)
route=s[i:j].replace('stride==4096','stride==8192').replace('cols==2048','cols==4096')
s=s[:i]+route.replace('down9','qkv9').replace('down shape','QKV shape')+s[i:]
s=change(s,'?"DR":"RD"','?"QD":"DQ"')
s=change(s," int policy=c=='D'?(round?5:6):4;",''' int policy=(c=='Q'?7:5)+(round==0);
 qkv9::resident=true;
 qkv9::rows=64;
 qkv9::profile={};
 qkv9::visited=qkv9::calls=0;''')
s=change(s,"(c=='D'?31:0)","31")
s=change(s,"(c=='D'?((1ULL<<32)-2):0)","((1ULL<<32)-2)")
s=change(s,' const auto &d=down9::profile;', ''' const auto &aQ=qkv9::profile;
 check(aQ.ends==(c=='Q'?32:0) && qkv9::calls==size_t(aQ.ends),"QKV calls");
 check(qkv9::visited==(c=='Q'?((1ULL<<33)-2):0),"QKV coverage");
 cout<<"qkv "<<aQ.ends<<" "<<aQ.launch<<" "<<aQ.suffix<<" "<<aQ.wait<<" "
     <<aQ.output<<" "<<aQ.barrier<<" "<<aQ.all<<endl;
 const auto &d=down9::profile;''')
s=change(s,' down9::queue.reset();',''' check(qkv9::initialized==((1ULL<<33)-2),"QKV bank");
 cout<<"qkvbank "<<qkv9::width<<" "<<qkv9::slots.size()<<" "<<qkv9::direct_ms<<endl;
 qkv9::queue.reset();
 down9::queue.reset();''')
p.write_text(s)
