// SPDX-License-Identifier: AGPL-3.0-only
#include "graph.cpp"
#include <fstream>
#include <iostream>
int main(int argc,char **argv)try{
    if(argc!=3)return 2;
    Session s(argv[1],4);
    std::ifstream ref(argv[2],std::ios::binary);
    std::ofstream out("attention.bin",std::ios::binary);
    for(auto key:{"attn_gate","attn_k","attn_v"}){
        auto w=s.w.get(std::string("blk.0.")+key+".weight");
        require(w->type==GGML_TYPE_Q8_0 && w->ne[0]==H &&
                w->ne[1]==(std::string(key)=="attn_gate"?3072:1024),"projection");
        out.write((char*)w->data,ggml_nbytes(w));
    }
    Vec z(V);
    for(int i=0;i<96;i++){
        require(bool(ref.read((char*)z.data(),V*4)),"logits");
        Vec x;
        {
            Step a(s,1,-1);
            auto ids=ggml_new_tensor_1d(a.c,GGML_TYPE_I32,1);
            *(int*)ids->data=std::max_element(z.begin(),z.end())-z.begin();
            x=a.result(a.norm(ggml_get_rows(a.c,a.weight("token_embd"),ids),"token_embd_norm"),0);
        }
        Step b(s,1,0);
        auto v=b.result(b.norm(b.input(x),"attn_norm"),1);
        out.write((char*)v.data(),H*4);
    }
    out.close();require(out.good(),"fixture");
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
