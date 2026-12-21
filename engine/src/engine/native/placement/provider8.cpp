// SPDX-License-Identifier: AGPL-3.0-only
// One graph caller owns the provider and all of its resident banks.
#include "graph8.h"
#define INK_GRAPH8
#include "parallel8.cpp"

struct Bank8 {
    bool live;
    Reference ra,rb,rc,rd;
    Projection a;
    Batch<50> b;
    Batch<48> c;
    Batch<47> d;
    Fold s9;
    std::vector<int32_t> part;
    Team team;
    Bank8(Routed8 *r,bool hw):live(hw),
        ra(r[0].weights,r[0].scale,109),rb(r[1].weights,r[1].scale,50),
        rc(r[2].weights,r[2].scale,48),rd(r[3].weights,r[3].scale,47),
        a(ra,false,false),b(rb,false,false),c(rc,false,false),d(rd,false,false),
        s9(3,a,live),part(8*plane),team(a,b,c){
        a.pack_cpu();b.pack_cpu();c.pack_cpu();d.pack_cpu();
        team.extra=&d;
        team.advance=true;
    }
    bool run(Routed8 *r,const float *x){
        if(s9.disabled)return false;
        int n=0;
        for(auto ref:{&ra,&rb,&rc,&rd}){
            const auto &job=r[n++];
            require(job.count>0 && job.count<=ref->M,"routed rows");
            float *dst=static_cast<float*>(ref->x->data);
            for(int i=0;i<job.count;i++)
                memcpy(dst+i*H,x+(job.rows[i]/8)*H,H*sizeof(float));
            std::fill(dst+job.count*H,dst+ref->M*H,0.f);
        }
        active=&a;
        team.fourth=false;
        windows.reset('C',live);
        team.start(4,true,true);team.join();
        team.start(4,false,false);
        try{
            s9.run(a,live,part.data(),true);
        }catch(...){
            windows.cancel();
            team.join();
            throw;
        }
        if(s9.disabled)windows.cancel();
        team.join();
        if(s9.disabled)return false;
        for(int w=1;w<=2;w++){
            auto ready=live?std::max({timeline[w][0].t[1],timeline[w][1].t[1],timeline[w][2].t[1]}):timeline[w][3].t[1];
            for(int i=0;i<4;i++)
                require(ready<=(w==1?team.opened[i]:windows.resumed[i]),"early columns");
        }
        r[0].result=a.result.data();r[1].result=b.result.data();
        r[2].result=c.result.data();r[3].result=d.result.data();
        return true;
    }
};
Bank8 *prepare8(Routed8 *jobs,bool live){
    ink_mode='S';
    if(setenv("ROCKET_MM_NT","768",1) || !ink_fit(6,256))return nullptr;
    return new Bank8(jobs,live);
}
void release8(Bank8 *bank){delete bank;}
bool dispatch8(Bank8 *bank,Routed8 *jobs,const float *x){return bank->run(jobs,x);}
