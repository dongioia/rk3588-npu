// SPDX-License-Identifier: AGPL-3.0-only
// Shared methods of the standalone benchmark and the graph check.
    // Four consecutive output columns per SDOT vector. Each lane holds one
    // column's four coefficients. Down needs only 16 non-padding codes.
    std::vector<int8_t> codes;
    Vec multipliers,super;
    void pack_cpu(){
        auto start=Clock::now();
        const int words=down?4:8;
        codes.resize(size_t(H)*groups*words*4);
        multipliers.resize(H*groups);
        if(!down)super.resize(H*9);
        pack_range(0,H);
        std::cout<<"pack_cpu "<<ms(start)<<" "
                 <<codes.size()+4*(multipliers.size()+super.size())<<std::endl;
    }
    void pack_range(int first,int last){
        const int words=down?4:8;
        for(int j=first;j<last;j+=4){
            for(int g=0;g<groups;++g){
                for(int l=0;l<4;++l){
                    multipliers[j*groups+g*4+l]=t.sub[(j+l)*groups+g];
                    for(int u=0;u<words;++u)
                        memcpy(&codes[((j*groups+g*4)*words+u*4+l)*4],
                               &t.w[(g*H+j+l)*width+u*4],4);
                }
            }
            if(!down)for(int b=0;b<9;++b)for(int l=0;l<4;++l)
                super[j*9+b*4+l]=t.block[(j+l)*9+b];
        }
    }
    template<bool D> void fused(int first=0,int last=H){
        constexpr int per=D?16:32;
#ifdef _OPENMP
#pragma omp parallel for num_threads(4) schedule(static)
#endif
        for(int j=first;j<last;j+=4){
            for(int i=0;i<M;i+=4){
                float32x4_t acc[4][4]{},total[4]{};
                for(int g=0;g<groups;++g){
                    const auto *w=&codes[(j*groups+g*4)*per];
                    const auto sc=vld1q_f32(&multipliers[j*groups+g*4]);
                    int32x4_t dot[4]{};
                    for(int q=0;q<per;q+=16){
                        auto y=vld1q_s8_x4(w+q*4);
                        for(int b=0;b<4;++b){
                            auto x=vld1q_s8(&t.a[(g*P+i+b)*width+q]);
                            auto v=vdotq_laneq_s32(dot[b],y.val[0],x,0);
                            v=vdotq_laneq_s32(v,y.val[1],x,1);
                            v=vdotq_laneq_s32(v,y.val[2],x,2);
                            dot[b]=vdotq_laneq_s32(v,y.val[3],x,3);
                        }
                    }
                    for(int b=0;b<4;++b){
                        if constexpr(D){
                            auto d=vmulq_n_f32(sc,t.act[(i+b)*groups+g]);
                            auto &v=acc[b][g%4];
                            v=vfmaq_f32(v,vcvtq_f32_s32(dot[b]),d);
                        }else{
                            auto &v=acc[b][g%2];
                            v=vfmaq_f32(v,vcvtq_f32_s32(dot[b]),sc);
                            if(g%8==7){
                                auto sb=vld1q_f32(&super[j*9+g/8*4]);
                                auto d=vmulq_n_f32(sb,t.act[(i+b)*groups+g]);
                                auto partial=vaddq_f32(acc[b][0],acc[b][1]);
                                total[b]=vfmaq_f32(total[b],partial,d);
                                acc[b][0]=acc[b][1]=vdupq_n_f32(0);
                            }
                        }
                    }
                }
                for(int b=0;b<4 && i+b<M;++b){
                    auto &v=acc[b];
                    auto sum=D?vaddq_f32(vaddq_f32(v[0],v[1]),vaddq_f32(v[2],v[3]))
                              :vmulq_n_f32(total[b],0.5f);
                    vst1q_f32(&result[(i+b)*H+j],vmulq_n_f32(sum,ref.factor));
                }
            }
        }
    }
