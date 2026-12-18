// SPDX-License-Identifier: AGPL-3.0-only
#include "graph.cpp"
#include <fstream>
#include <iostream>
int main(int argc,char **argv)try{
    if(argc!=3)return 2;
    Session s(argv[1],4);
    Vec x;
    {
        Step a(s,128,-1);
        auto ids=ggml_new_tensor_1d(a.c,GGML_TYPE_I32,128);
        require(bool(std::ifstream(argv[2],std::ios::binary).read((char*)ids->data,512)),"ids");
        for(int i=0;i<128;i++)require(unsigned(((int*)ids->data)[i])<V,"token");
        x=a.result(a.norm(ggml_get_rows(a.c,a.weight("token_embd"),ids),"token_embd_norm"),0);
    }
    Step b(s,128,0);
    auto a=b.norm(b.input(x),"attn_norm");
    auto w=b.weight("attn_gate");
    require(w->ne[0]==H && w->ne[1]==3072 && w->type==GGML_TYPE_Q8_0,"gate");
    auto y=b.result(b.mm("attn_gate",a),1);
    std::ofstream out("gate.routed",std::ios::binary);
    out.write((char*)a->data,128*H*4);
    out.write((char*)w->data,ggml_nbytes(w));
    out.write((char*)y.data(),y.size()*4);
    out.close();require(out.good(),"output");
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
