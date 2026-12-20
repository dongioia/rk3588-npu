# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
src=Path(__file__).resolve().parent
if Path('gate.cpp').exists() or Path('bundle.py').exists():
    raise FileExistsError('run in an empty build directory')
s=(src.parent/'placement'/'bundle.py').read_text()
i=s.index("Path('planes.c')")
s=s[:i]+'''s='extern void stamp_bonsai(int,int);\\n'+s
for mark,key in enumerate(['if ((t->ret = rocket_submit_tasks_pre(fd, w->submit_dt, tasks, nb,',
                           'if (prof) { t_submit += rki_now_ms() - t0;',
                           'if (prof) { t_wait += rki_now_ms() - t0;',
                           'if(ink_native)ink_reduce(t->idx,w->n0,nb,ob);']):
    assert s.count(key)==1,key
    s=s.replace(key,'stamp_bonsai(t->idx,'+str(mark)+'); '+key+(' stamp_bonsai(t->idx,4);' if mark==3 else ''))
'''+s[i:]
with Path('bundle.py').open('x') as out:
    out.write(s)
s=(src/'gate.cpp').read_text()
k='extern "C" void ink_reduce'
assert s.count(k)==1
s=s.replace(k,r"""
struct alignas(128) Row {
    long long t[5],cpu[5];
};
static Row rows[B][3];
static long long enter[B],leave[B];
static long long wall(clockid_t id=CLOCK_MONOTONIC){
    timespec t;
    if(clock_gettime(id,&t))std::abort();
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
extern "C" void stamp_bonsai(int worker,int p){
    if(worker<0||worker>=3||p<0||p>=5||block<0||block>=B)std::abort();
    Row &a=rows[block][worker];
    a.t[p]=wall();
    a.cpu[p]=wall(CLOCK_THREAD_CPUTIME_ID);
}
static void dump(int text,int round){
    long long sums[9]{},all[8]{},count[3]{};
    for(int b=0;b<B;b++){
        int idx=0;
        for(int j=0;j<3;j++){
            const auto &s=rows[b][j];
            require(enter[b]<=s.t[0]&&s.t[4]<=leave[b],"limits");
            for(int p=0;p<4;p++){
                require(s.t[p]<=s.t[p+1]&&s.cpu[p]<=s.cpu[p+1],"order");
                all[p]+=s.t[p+1]-s.t[p];
                all[p+4]+=s.cpu[p+1]-s.cpu[p];
            }
            if(s.t[4]>rows[b][idx].t[4])idx=j;
        }
        const auto &s=rows[b][idx];
        count[idx]++;
        sums[0]+=s.t[0]-enter[b];
        for(int p=0;p<4;p++)sums[1+p]+=s.t[p+1]-s.t[p];
        sums[5]+=leave[b]-s.t[4];
        sums[6]+=s.cpu[4]-s.cpu[3];
        sums[7]+=s.cpu[2]-s.cpu[1];
        sums[8]+=leave[b]-enter[b];
    }
    std::cout<<"phase "<<text<<" "<<round;
    for(auto x:sums)std::cout<<" "<<x;
    for(auto x:all)std::cout<<" "<<x;
    for(auto x:count)std::cout<<" "<<x;
    std::cout<<std::endl;
}
"""+k)
s=s.replace('if(live)require(!ink_planes','if(live){enter[block]=wall();require(!ink_planes').replace('1),"Rocket");','1),"Rocket");leave[block]=wall();}')
s=s.replace('require(!bad,"identity");','require(!bad,"identity");if(live&&m==\'R\')dump(text,r);')
if s.count('enter[block]=wall()')!=1 or s.count('leave[block]=wall()')!=1 or s.count('dump(text,r)')!=1:
    raise ValueError('gate anchors changed')
with Path('gate.cpp').open('x') as out:
    out.write(s)
