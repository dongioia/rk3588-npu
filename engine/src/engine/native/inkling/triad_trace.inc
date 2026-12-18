// SPDX-License-Identifier: AGPL-3.0-only
// Test-only adapter for the first visit to physical layer 11.
void triad_trace(Step &s,T dst,const ggml_tensor *ids,const ggml_tensor *x,
                 const std::string &dir,bool replay){
    auto w=s.weight("ffn_gate_up_exps");
    auto scale=ggml_get_tensor(s.s.w.tensors.get(),(s.prefix+"ffn_gate_up_exps.scale").c_str());
    require(w->type==GGML_TYPE_IQ3_XXS && w->ne[0]==H && w->ne[1]==H &&
            w->ne[2]==128 && w->nb[1]==ggml_row_size(w->type,H) &&
            x->type==GGML_TYPE_F32 && x->nb[0]==4 && x->ne[0]==H &&
            x->ne[1]==128 && (!scale || (scale->type==GGML_TYPE_F32 && ggml_nelements(scale)==128 && ggml_is_contiguous(scale))),"trace layout");
    std::array<std::vector<std::pair<int,int>>,128> by_id;
    for(int i=0;i<128;i++)for(int j=0;j<8;j++){
        int id;
        memcpy(&id,(char*)ids->data+i*ids->nb[1]+j*ids->nb[0],4);
        require(id>=0 && id<128,"route");
        by_id[id].emplace_back(i,j);
    }
    for(auto label:{"npu","gpu","cpu"}){
        auto it=std::max_element(by_id.begin(),by_id.end(),
            [](const auto &a,const auto &b){return a.size()<b.size();});
        int e=it-by_id.begin();
        require(!it->empty(),"empty expert");
        std::cout<<label<<" expert "<<e<<" rows "<<it->size()<<std::endl;
        if(!replay){
            std::ofstream out(std::string(label)+".routed",std::ios::binary);
            float factor=scale?static_cast<float*>(scale->data)[e]:1.f;
            out.write((char*)&factor,4);
            out.write((char*)w->data+e*w->nb[2],H*w->nb[1]);
            for(auto [i,j]:*it)out.write((char*)x->data+i*x->nb[1],H*4);
            for(auto [i,j]:*it)out.write((char*)dst->data+i*dst->nb[2]+j*dst->nb[1],H*4);
            out.close();
            require(out.good(),"trace write");
        }else{
            std::ifstream in(dir+"/"+label+".f32",std::ios::binary);
            Vec row(H);
            for(auto [i,j]:*it){
                auto p=(char*)dst->data+i*dst->nb[2]+j*dst->nb[1];
                in.read((char*)row.data(),H*4);
                require(in && !memcmp(p,row.data(),H*4),"triad mismatch");
                memcpy(p,row.data(),H*4);
            }
            require(in.peek()==EOF,"extra output");
        }
        it->clear();
    }
}
