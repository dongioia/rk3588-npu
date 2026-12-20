# SPDX-License-Identifier: AGPL-3.0-only
"""Extend the isolated joint benchmark in a fresh build directory."""
from pathlib import Path
import runpy

src = Path(__file__).resolve().parent
replace = runpy.run_path(str(src / 'joint.py'))['replace_once']

# Build the same four-row shader used in the resident width sweep.
shader = (src / 'pair_rows.comp').read_text()
shader = replace(shader, 'const int N=2304, stride=128*9;',
                 'int N=int(gl_NumWorkGroups.x)*64; const int stride=128*9;')
shader = shader.replace('vec2', 'vec4').replace('i=2*', 'i=4*')
for k in ('u+8', 'p'):
    offset = k[0] + '+stride' + k[1:]
    shader = replace(shader, f'x[{k}],x[{offset}]',
                     f'x[{k}],x[{offset}],x[{k}+2*stride],x[{k}+3*stride]')
shader = replace(shader, 'y[(i+1)*N+j]=sum.y;', '''y[(i+1)*N+j]=sum.y;
    y[(i+2)*N+j]=sum.z;
    y[(i+3)*N+j]=sum.w;''')
Path('four.comp').write_text(shader)

# One resident cache per shape. Each call stages its prepared prefix.
q = Path('integer_queue.inc').read_text()
q = replace(q, 'VkDeviceSize sizes[]', '''require(rows==64 && cols<=12288 && prop.limits.maxComputeWorkGroupSize[0]>=64 &&
                prop.limits.maxComputeWorkGroupInvocations>=64 && prop.limits.maxComputeWorkGroupCount[0]>=192 &&
                prop.limits.maxComputeWorkGroupCount[1]>=64,"compute limits");
        VkDeviceSize sizes[]''')
Path('integer_queue.inc').write_text(q)
q = replace(q, 'cols/64,rows,banks?1:groups', 'cols/64,rows/4,banks?1:groups')
Path('four_queue.inc').write_text(q.replace('triad_spv', 'four_spv'))
body = Path('joint.inc').read_text().replace('triad_spv.h', 'four_spv.h')
body = body.replace('integer_queue.inc', 'four_queue.inc')
for name in ('half9', 'full9'):
    Path(name+'.inc').write_text(replace(body, 'namespace joint', 'namespace '+name))

p = Path('panel_build.py')
s = replace(p.read_text(), 'tb_enabled==3 || tb_enabled==4', 'tb_enabled>=3 && tb_enabled<=5')
s = replace(s, 'tb_enabled==3?(ne01/192)*64:0',
            'tb_enabled==3?(ne01/192)*64:tb_enabled==4?(ne01/128)*64:ne01')
p.write_text(s)

p = Path('panel_bench.cpp')
s = replace(p.read_text(), '#include "joint.inc"', '''#include "joint.inc"
#include "half9.inc"
#include "full9.inc"
#include <time.h>
static long long cpu_ns(){
    timespec t;
    check(clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t)==0,"cpu clock");
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
static void route(int cols,int stride,const void *w,const void *x,float *out) noexcept{
    check(stride==12288 && (cols==4096 || cols==6144 || cols==12288),"9B routing");
    auto f=cols==4096?joint::run:cols==6144?half9::run:full9::run;
    f(cols,stride,w,x,out);
}''')
s = replace(s, 'bind_queue(joint::run);', 'bind_queue(route);')
s = s[:s.index(' mode(3);')] + s[s.index(' }\n long start=ftell(ref);'):]
s = replace(s, 'string order=write?"S":(index?"GFPPFG":"PFGGFP");', '''
 for(int round=0;round<3;round++){
 string order=(index+round)%2?"MHGPS":"SPGHM";''')
s = replace(s, ' index++;', ' }\n index++;')
s = replace(s, "if(mode)mode(c=='G'?3:c=='F'?4:2);", '''
 cout<<"enter "<<index<<" "<<round<<" "<<c<<endl;
 int policy=c=='S'?0:c=='P'?2:c=='G'?3:c=='H'?4:5;
 mode(policy);
 auto tick=cpu_ns();''')
s = replace(s, 'double pre=pass(ids.data(),n),decode=0;', '''double pre=pass(ids.data(),n),decode=0;
 long long pre_cpu=cpu_ns()-tick,decode_cpu=0;
 check(joint::calls==(c=='G'?62u:0u) && half9::calls==(c=='H'?62u:0u) &&
       full9::calls==(c=='M'?62u:0u),"prefill count");
 joint::calls=half9::calls=full9::calls=0;''')
s = replace(s, 'if(mode)check(mode(2)==1,"kernel coverage");',
            'check(mode(policy?2:0)==(policy!=0),"kernel coverage");')
s = replace(s, 'if(j<steps)decode+=pass(&tok,1);', '''if(j<steps){
    tick=cpu_ns();
    decode+=pass(&tok,1);
    decode_cpu+=cpu_ns()-tick;
 }''')
s = replace(s, 'check(joint::calls==(c==\'G\'?joint::bank.size():0),"GPU count");',
            'check(!joint::calls&&!half9::calls&&!full9::calls,"CPU decode");')
s = replace(s, '<<" "<<ru.ru_maxrss<<endl;', '<<" "<<ru.ru_maxrss<<" "<<round<<" "<<pre_cpu<<" "<<decode_cpu<<endl;')
s = replace(s, ' joint::queue.reset();joint::bank.clear();', ''.join(f'''
 check({ns}::width=={width} && {ns}::bank.size()==62,"weight bank");
 cout<<"bank "<<{width}<<" "<<{ns}::bank.size()<<" "<<{ns}::prepare_ms<<endl;
 {ns}::queue.reset();{ns}::bank.clear();''' for ns,width in
          [('joint',4096),('half9',6144),('full9',12288)]))
p.write_text(s)
