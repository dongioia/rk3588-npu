# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the instrumented resident comparison in a fresh build directory."""
from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
inputs = runpy.run_path(str(root/'length_inputs.py'))['inputs']
change = runpy.run_path(str(root/'resident9.py'))['change']

def edit(name, pairs):
    p = Path(name)
    s = p.read_text()
    for before, after in pairs:
        s = change(s, before, after)
    p.write_text(s)

# Retain one queue and 62 weight slots. Select Y at recording time.
edit('four_queue.inc', [
    ('recorded[slots]', 'recorded[3][slots]'),
    ('rows==64 && cols<=', 'rows==128 && cols<='),
    ('rows==64 && banks', 'rows==128 && banks'),
    ('        auto &cmd=recorded[slot];', '''        for(int shape=0;shape<3;shape++){
        auto &cmd=recorded[shape][slot];'''),
    ('cmd,cols/64,rows/4,', 'cmd,cols/64,8u<<shape,'),
    ('check(vkEndCommandBuffer(cmd));', 'check(vkEndCommandBuffer(cmd));\n        }')])

# Pass the real graph width in tokens to the owner. Never guess from the prompt.
edit('panel_kernel.inc', [('(*tb_queue_fn)(int,int,const void *', '(*tb_queue_fn)(int,int,int,const void *')])
edit('panel_build.py', [
    ('ne11==64 &&', '(ne11==32 || ne11==64 || ne11==128) &&'),
    ('ne1==64 && params->wdata', 'ne1==ne11 && params->wdata'),
    ('i<64;i+=4)', 'i<ne11;i+=4)'),
    ('tb_queue(cols,ne01,src0->data,q,NULL)', 'tb_queue(cols,ne01,ne11,src0->data,q,NULL)'),
    ('tb_queue(cols,ne01,src0->data,q,(float*)dst->data)',
     'tb_queue(cols,ne01,ne11,src0->data,q,(float*)dst->data)'),
    ('ggml_barrier(params->threadpool);\\n        ggml_compute_forward_mul_mat_scale',
     'ggml_barrier(params->threadpool);\\n        if(!ith)tb_queue(0,0,ne11,NULL,NULL,NULL);\\n        ggml_compute_forward_mul_mat_scale')])

edit('half9.inc', [
    ('static bool resident;', '''static bool resident;
static int rows;
struct Profile {
    long long copy_wall, copy_cpu, launch, suffix, wait, output, barrier, all, begin, mark;
    int ends;
};
static Profile profile;
static long long stamp(clockid_t clock=CLOCK_MONOTONIC){
    timespec t;
    if(clock_gettime(clock,&t))std::abort();
    return t.tv_sec*1000000000LL+t.tv_nsec;
}'''),
    ('if(!out){', '''if(!out){
            profile.begin=stamp();'''),
    ('IntegerQueue>(64,cols', 'IntegerQueue>(128,cols'),
    ('memcpy(queue->weight(0),record.data(),IntegerQueue::prefix);', '''auto cpu=stamp(CLOCK_THREAD_CPUTIME_ID);
                auto start=stamp();
                memcpy(queue->weight(0),record.data(),IntegerQueue::prefix);
                profile.copy_wall+=stamp()-start;
                profile.copy_cpu+=stamp(CLOCK_THREAD_CPUTIME_ID)-cpu;'''),
    ('queue->cmd=queue->recorded[resident?slot:0];', '''auto launch=stamp();
            queue->cmd=queue->recorded[rows==32?0:rows==64?1:2][resident?slot:0];'''),
    ('u<64*128;', 'u<rows*128;'),
    ('queue->submit_work();', '''queue->submit_work();
            profile.mark=stamp();
            profile.launch+=profile.mark-launch;'''),
    ('queue->finish_work();', '''auto start=stamp();
            profile.suffix+=start-profile.mark;
            queue->finish_work();
            auto ready=stamp();
            profile.wait+=ready-start;'''),
    ('i<64;i++', 'i<rows;i++'),
    ('++calls;', '''profile.mark=stamp();
            profile.output+=profile.mark-ready;
            ++calls;''')])

p = Path('panel_bench.cpp')
p.write_text(inputs(p.read_text()))
edit('panel_bench.cpp', [
    ('route(int cols,int stride,const void', 'route(int cols,int stride,int rows,const void'),
    ('    check(stride==12288', '''    check(rows==half9::rows,"actual graph rows");
    if(!cols){
        auto &a=half9::profile;
        auto now=half9::stamp();
        a.barrier+=now-a.mark;
        a.all+=now-a.begin;
        ++a.ends;
        return;
    }
    check(stride==12288'''),
    ('decltype(&joint::run)', 'decltype(&route)'),
    (' half9::visited=0;', ''' half9::rows=n;
 half9::profile={};
 half9::visited=0;'''),
    (' cout<<"copies "', ''' auto &a=half9::profile;
 check(a.ends==62,"barrier count");
 cout<<"profile "<<a.copy_wall<<" "<<a.copy_cpu<<" "<<a.launch<<" "<<a.suffix<<" "
     <<a.wait<<" "<<a.output<<" "<<a.barrier<<" "<<a.all<<endl;
 cout<<"copies "''')])
