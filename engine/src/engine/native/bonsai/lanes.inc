// SPDX-License-Identifier: AGPL-3.0-only
// Keep one vector per dot lane across four columns. Pairwise sums match vaddvq_f32.
namespace {
char mode;
struct alignas(128) Timer { long long wall, cpu; };
Timer timers[3];
long long ticks(clockid_t id){
    timespec t;
    if(clock_gettime(id,&t))std::abort();
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
template<bool linear>
__attribute__((noinline)) void lanes(int first,const int32_t *p){
    for(int j=0;j<768;j+=4){
        auto w=&weights[(first+j)*B+block];
        float32x4_t scale={float(w[0].d),float(w[B].d),float(w[2*B].d),float(w[3*B].d)};
        for(int i=0;i<M;i++){
            int pos=i*N+first+j;
            auto state=carry.data()+(linear?(first+j)*M+4*i:pos);
            float32x4_t sum[4]{};
            if(block)for(int l=0;l<4;l++)sum[l]=state[l];
            for(int h=0;h<2;h++){
                auto a=p+(4*h*768+j)*M+4*i;
                auto d=vmulq_n_f32(scale,float(input[2*(i*B+block)+h].d));
                for(int l=0;l<4;l++)
                    sum[l]=vmlaq_f32(sum[l],vcvtq_f32_s32(vld1q_s32(a+l*768*M)),d);
            }
            for(int l=0;l<4;l++)state[l]=sum[l];
            if(block==B-1)
                vst1q_f32(out.data()+pos,vaddq_f32(vaddq_f32(sum[0],sum[1]),vaddq_f32(sum[2],sum[3])));
        }
    }
}
}
extern "C" void ink_reduce(int,int first,int count,const int32_t *p){
    if(first<0||first>=N||first%768||count!=8)std::abort();
    if(mode=='r'){reduce_gate(first,count,p,carry.data(),out.data());return;}
    if(mode=='l'){lanes<false>(first,p);return;}
    if(mode=='t'){lanes<true>(first,p);return;}
    auto &a=timers[first/768];
    auto w=ticks(CLOCK_MONOTONIC),c=ticks(CLOCK_THREAD_CPUTIME_ID);
    if(mode=='R')reduce_gate(first,count,p,carry.data(),out.data());
    else if(mode=='L')lanes<false>(first,p);
    else if(mode=='T')lanes<true>(first,p);
    else std::abort();
    a.cpu+=ticks(CLOCK_THREAD_CPUTIME_ID)-c;
    a.wall+=ticks(CLOCK_MONOTONIC)-w;
}
