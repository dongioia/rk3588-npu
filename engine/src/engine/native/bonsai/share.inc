// SPDX-License-Identifier: AGPL-3.0-only
// Mali owns the prefix. The other backend writes only the suffix.
    constexpr int widths[]={N,576,192};
    std::array<std::array<void*,B>,3> packs{};
    std::vector<int8_t> bank(B*N*256),x(M*256);
    std::vector<int32_t> temp(8*768*M);
    start=Clock::now();
    void *ctx=live?g1w8_rocket_i8_ctx_create(3):nullptr;
    require(!live||ctx,"context");
    size_t bytes=0;
    for(int b=0;b<B;b++){
        auto base=bank.data()+b*N*256;
        for(int j=0;j<N;j++)for(int k=0;k<64;k++)
            base[j*256+(k/32*4+(k/4)%4)*32+k%32]=value(weights[j*B+b],k);
        if(live)for(int id=0;id<3;id++){
            int n=widths[id];
            auto &p=packs[id][b];
            p=g1w8_rocket_i8_weights_pack_gw(ctx,M,256,n,base+(N-n)*256,32);
            require(p,"pack");
            bytes+=g1w8_rocket_i8_weights_bytes(p);
        }
    }
    if(live)std::vector<int8_t>().swap(bank);
    std::cout<<"npu_setup "<<ms(start)<<" "<<bytes<<std::endl;
    mode='t';
    chain_enabled=1;
    for(int text=0;text<2;text++){
        load(root+(text?"queue.q8":"porto.q8"),input);
        ggml_cpu_init();
        const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q2_0)->vec_dot;
#pragma omp parallel for num_threads(4)
        for(int i=0;i<M;i++)for(int j=0;j<N;j++)
            dot(K,&ref[i*N+j],0,weights.data()+j*B,0,input.data()+i*2*B,0,1);
        for(int r=0;r<(live?5:1);r++)for(char m:std::string((text+r)%2?"XPSRCDVA":"AVDCRSPX")){
            int id=m=='R'?0:m=='P'||m=='S'?1:m=='X'?2:-1;
            int prefix=m=='A'?0:m=='C'?768:id<0?N:N-widths[id];
            slice=id<0?0:widths[id]/3;
            std::fill(out.begin(),out.end(),NAN);
            if(prefix){
                gpu.cmd=gpu.commands[m=='V'?0:m=='D'?1:m=='C'?2:m=='X'?4:3];
                std::fill_n(static_cast<float*>(gpu.ptr[2]),out.size(),NAN);
            }
            uint64_t base[2];
            g1w8_ledger(base);
            Irqs before{};
            if(live && id>=0)before=read_irqs();
            auto finish=[&]{
                gpu.finish_work();
                auto y=static_cast<float*>(gpu.ptr[2]);
                for(int i=0;i<M;i++)memcpy(out.data()+i*N,y+i*N,prefix*4);
            };
            auto cost=ticks(CLOCK_PROCESS_CPUTIME_ID);
            start=Clock::now();
            if(prefix){
                auto a=static_cast<int32_t*>(gpu.ptr[0]);
                for(int u=0;u<M*2*B;u++){
                    memcpy(a+9*u,input[u].q,32);
                    float d=input[u].d;memcpy(a+9*u+8,&d,4);
                }
                gpu.submit_work();
                if(m=='S')finish();
            }
            if(m=='A'||m=='C')cpu(prefix);
            if(id>=0)for(block=0;block<B;block++){
                for(int i=0;i<M;i++)for(int u=0;u<8;u++)
                    memcpy(x.data()+(i*8+u)*32,input[(i*B+block)*2+u/4].q,32);
                if(live)require(!ink_planes(ctx,8,x.data(),temp.data(),packs[id][block],1),"Rocket");
                else for(int first=0;first<3*slice;first+=slice){
#pragma omp parallel for num_threads(4)
                    for(int u=0;u<8;u++)for(int j=0;j<slice;j++)for(int i=0;i<M;i++){
                        auto w=bank.data()+(block*N+prefix+first+j)*256+u*32;
                        auto a=x.data()+(i*8+u)*32;
                        int32x4_t d{};
                        for(int k=0;k<32;k+=16)d=vdotq_s32(d,vld1q_s8(w+k),vld1q_s8(a+k));
                        temp[(u*slice+j/4*4)*M+4*i+j%4]=vaddvq_s32(d);
                    }
                    ink_reduce(0,first,8,temp.data());
                }
            }
            if(prefix && m!='S')finish();
            double elapsed=ms(start);
            cost=ticks(CLOCK_PROCESS_CPUTIME_ID)-cost;
            if(live && id>=0)chain_report(text,r,m,before,base);
            int bad=0;
            for(size_t j=0;j<out.size();j++)if(!std::isfinite(out[j])||memcmp(&out[j],&ref[j],4))bad++;
            std::cout<<"compare "<<text<<" "<<r<<" "<<m<<" "<<elapsed<<" "<<bad<<" "<<cost<<std::endl;
            require(!bad,"identity");
        }
    }
    if(ctx){
        for(auto &group:packs)for(auto p:group)g1w8_rocket_i8_weights_free(ctx,p);
        g1w8_rocket_i8_ctx_free(ctx);
    }
