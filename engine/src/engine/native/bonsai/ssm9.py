# SPDX-License-Identifier: AGPL-3.0-only
"""Factorial test of attention gate and SSM output on the resident Q path."""
from pathlib import Path
import runpy

base = runpy.run_path(str(Path(__file__).with_name('qkv9.py')))['base']
clone, change = base['clone'], base['change']
clone('qkv_queue.inc','square_queue.inc',[
    ('slots=33','slots=25'), ('4096ULL','2048ULL'), ('cols==4096','cols==2048')])

# Keep the original policy in the low bits so that Q, down and decode
# have the same coverage in every run. Bind the two new queues separately.
p=Path('panel_kernel.inc')
s=change(p.read_text(),'static int tb_enabled;', 'static int tb_enabled, tb_square;')
s=change(s,'tb_enabled = on;', 'tb_square = on >> 4; tb_enabled = on & 15;')
p.write_text(s+'''
static tb_queue_fn tb_gate, tb_ssm;
__attribute__((visibility("default"))) void tb_squares(tb_queue_fn, tb_queue_fn);
void tb_squares(tb_queue_fn g, tb_queue_fn s){tb_gate=g; tb_ssm=s;}
''')

p=Path('panel_build.py')
patch=r'''
for bit,role,queue in [(1,'attn_gate','tb_gate'),(2,'ssm_out','tb_ssm')]:
    square=qhook
    for old,new in [
        ('ne01==8192','ne01==4096'),
        ('(strstr(src0->name,".attn_qkv.weight") || strstr(src0->name,".attn_q.weight"))',
         f'((tb_square & {bit}) && strstr(src0->name,".{role}.weight"))'),
        ('tb_queue(0,8192,','tb_queue(0,4096,'),('tb_queue',queue)]:
        assert old in square,old
        square=square.replace(old,new)
    s=s[:i]+square+'\n'+s[i:]
'''
p.write_text(change(p.read_text(),'patched=Path',patch+'\npatched=Path'))

p=Path('panel_bench.cpp')
s=change(p.read_text(),'string order=(index/3+round)%2?"QD":"DQ";','''const char *orders[]={"QGBS","GSQB","SBGQ","BQSG"};
 string order=orders[index/3];
 if(round==2)std::reverse(order.begin(),order.end());''')
s=change(s," int policy=(c=='Q'?7:5)+(round==0);",''' const int mask=(c=='G'?1:c=='S'?2:c=='B'?3:0);
 int policy=(mask<<4)+7+(round==0);''')
s=change(s,"(c=='Q'?32:0)","32")
s=change(s,"(c=='Q'?((1ULL<<33)-2):0)","((1ULL<<33)-2)")
s=change(s,' bind_queue(route);',''' bind_queue(route);
 using callback=decltype(&route);
 auto squares=(void(*)(callback,callback))dlsym(RTLD_DEFAULT,"tb_squares");
 check(squares,"square binding");
 squares(route_gate,route_ssm);''')
for bit,name in [(1,'gate'),(2,'ssm')]:
    ns=name+'9'
    clone('qkv9.inc',ns+'.inc',[
        ('namespace qkv9','namespace '+ns),('qkv_queue','square_queue'),('slot<=32','slot<=24')])
    s=change(s,'#include "qkv9.inc"',f'#include "{ns}.inc"\n#include "qkv9.inc"')
    route=f'''static void route_{name}(int cols,int stride,int rows,const void *w,const void *x,float *out) noexcept{{
    check(rows==64 && stride==4096 && (cols==2048 || !cols),"{name} shape");
    if(cols){ns}::run(cols,stride,w,x,out);
    else{{
        auto &a={ns}::profile;
        auto now={ns}::stamp();
        a.barrier+=now-a.mark;
        a.all+=now-a.begin;
        ++a.ends;
    }}
}}
'''
    s=change(s,'static void route(',route+'static void route(')
    s=change(s,' qkv9::resident=true;',f''' {ns}::resident=true;
 {ns}::rows=64;
 {ns}::profile={{}};
 {ns}::visited={ns}::calls=0;
 qkv9::resident=true;''')
    s=change(s,' const auto &aQ=',f''' {{
    const auto &v={ns}::profile;
    check(v.ends==((mask&{bit})?24:0) && {ns}::calls==size_t(v.ends),"{name} calls");
    check({ns}::visited==((mask&{bit})?((1ULL<<25)-2):0),"{name} coverage");
    cout<<"{name} "<<v.ends<<" "<<v.launch<<" "<<v.suffix<<" "<<v.wait<<" "
        <<v.output<<" "<<v.barrier<<" "<<v.all<<endl;
 }}
 const auto &aQ=''')
    s=change(s,' qkv9::queue.reset();',f''' check({ns}::initialized==((1ULL<<25)-2),"{name} bank");
 cout<<"{name}bank "<<{ns}::width<<" "<<{ns}::slots.size()<<" "<<{ns}::direct_ms<<endl;
 {ns}::queue.reset();
 qkv9::queue.reset();''')
p.write_text(s)
