// SPDX-License-Identifier: AGPL-3.0-only
double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
#include "integer_queue.inc"
void pack(const block_q8_0 *p,void *buf,int stride,int j){
    auto dst=static_cast<int32_t*>(buf);
    for(int g=0;g<72;g++){
        for(int k=0;k<8;k++)memcpy(dst+(9*g+k)*stride+j,p[g].qs+4*k,4);
        float f=ggml_fp16_to_fp32(p[g].d);
        memcpy(dst+(9*g+8)*stride+j,&f,4);
    }
}
struct MaliGate:IntegerQueue{
    static constexpr int cols=3072;
    uint64_t completed=0;
    bool pending=false;
    std::exception_ptr failure;
    static constexpr int banks=12;
    int index[24]{},used=0;
    MaliGate():IntegerQueue(1,cols,72,banks){}
    void add(T w,int layer){
        if(used>=banks)return;
        require(w->ne[0]==H && w->ne[1]==cols && ggml_is_contiguous(w) &&
                w->type==GGML_TYPE_Q8_0,"gate shape");
        for(int j=0;j<cols;j++)pack(static_cast<block_q8_0*>(w->data)+72*j,static_cast<int32_t*>(ptr[1])+used*cols*648,cols,j);
        index[layer]=++used;
    }
    int bank=0;
    static void launch(T,const ggml_tensor *x,int ith,int,void *ctx){
        if(ith)return;
        auto &m=*static_cast<MaliGate*>(ctx);
        GGML_ASSERT(!m.pending);
        block_q8_0 q[72];
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float((const float*)x->data,q,H);
        pack(q,m.ptr[0],1,0);
        static_cast<int32_t*>(m.ptr[0])[648]=m.bank;
        try{m.submit_work();}
        catch(...){m.failure=std::current_exception();return;}
        m.pending=true;
    }
    static void collect(T dst,const ggml_tensor *,const ggml_tensor *,int ith,int,void *ctx){
        if(ith)return;
        auto &m=*static_cast<MaliGate*>(ctx);
        if(!m.failure){
            GGML_ASSERT(m.pending);
            try{m.finish_work();}
            catch(...){m.failure=std::current_exception();}
        }
        if(m.failure){
            memset(dst->data,0,4*cols);
            return;
        }
        memcpy(dst->data,m.ptr[2],4*cols);
        m.pending=false;
        ++m.completed;
    }
};
