// SPDX-License-Identifier: AGPL-3.0-only
// One session, one writer. Each repeated physical layer owns its bank.
struct Placement {
    static constexpr int cols=1024, capacity=64, banks=12;
    IntegerQueue q{capacity,cols,72,13};
    int key[banks], selected=-1, stage=-1, bank=-1;
    bool enabled=false;
    uint64_t visits=0,loads=0,dispatches=0,routed=0,blocked=0;
    std::exception_ptr error;
    Placement(){std::fill_n(key,banks,-1);}
    // The Q8_K row quantization is shared with the CPU projection.
    void choose(Adaptive &a){
        selected=stage=-1;
        if(!enabled || error || a.layer<6 || a.layer>=18)return;
        ++visits;
        bank=a.layer-6;
        int candidate=-1,largest=0;
        for(int i=0;i<a.jobs;i++){
            const auto &j=a.work[i];
            largest=std::max(largest,j.count);
            if(j.count<32 || j.count>capacity)continue;
            if(j.id==key[bank])selected=i;
            if(candidate<0 || j.count>a.work[candidate].count)candidate=i;
        }
        if(largest<80 || candidate<0){selected=-1;++blocked;return;}
        if(selected<0){
            // No second unpack. Copy the original CPU panels as they are computed.
            stage=candidate;
            key[bank]=-1;
            return;
        }
        auto &j=a.work[selected];
        auto x=static_cast<int32_t*>(q.ptr[0]);
        for(int i=0;i<j.count;i++){
            const auto row=a.input[j.row[i]/8];
            for(int b=0;b<9;b++){
                for(int u=0;u<8;u++)memcpy(x+((b*8+u)*capacity+i)*8,row[b].qs+u*32,32);
                memcpy(x+capacity*576+i*9+b,&row[b].d,4);
            }
        }
        memcpy(x+capacity*585,&j.scale,4);
        x[capacity*585+1]=bank;
        x[capacity*585+2]=j.count;
        try{q.submit_work();++dispatches;routed+=j.count;}
        catch(...){error=std::current_exception();selected=-1;}
    }
    void store(const Panel &p,int j){
        auto w=static_cast<int32_t*>(q.ptr[1])+bank*657*cols;
        for(int g=0;g<72;g++){
            for(int k=0;k<8;k++)memcpy(w+(8*g+k)*cols+j,p.code[g][k],16);
            memcpy(w+(576+g)*cols+j,p.sub[g],16);
        }
        for(int b=0;b<9;b++)memcpy(w+(648+b)*cols+j,p.scale[b],16);
    }
    void join(Adaptive &a,float *out){
        if(selected<0)return;
        auto &job=a.work[selected];
        try{
            q.finish_work();
            for(int i=0;i<job.count;i++)
                memcpy(out+job.row[i]*H,static_cast<float*>(q.ptr[2])+i*cols,cols*4);
        }catch(...){error=std::current_exception();}
    }
};
std::unique_ptr<Placement> placement;
