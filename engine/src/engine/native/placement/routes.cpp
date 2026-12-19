// SPDX-License-Identifier: AGPL-3.0-only
#define INKLING_CALIBRATE
#include "graph.cpp"
#include <fstream>
#include <iostream>
namespace {
int visits=0;
void collect(Step &s,int slot){
    auto ids=s.selected;
    require(ids->ne[0]==8 && ids->ne[1]==128 && ids->type==GGML_TYPE_I32,"routing");
    int counts[128]{};
    for(int i=0;i<128;i++){
        bool seen[128]{};
        for(int j=0;j<8;j++){
            int id;
            memcpy(&id,(const char*)ids->data+i*ids->nb[1]+j*ids->nb[0],4);
            require(id>=0 && id<128 && !seen[id],"expert id");
            seen[id]=true;
            counts[id]++;
        }
    }
    auto w=s.weight("ffn_gate_up_exps");
    std::cout<<"route "<<slot<<" "<<s.layer<<" "<<ggml_type_name(w->type);
    for(int k:counts)std::cout<<" "<<k;
    std::cout<<std::endl;
    ++visits;
}
}
int main(int argc,char **argv)try{
    if(argc!=4)return 2;
    unsigned char plan[96];
    for(int i=0;i<48;i++){
        int p=i<6?i:i>=42?i-24:6+(i-6)%12;
        plan[2*i]=p;plan[2*i+1]=i>=18&&i<42?i+6:p;
    }
    for(int j=2;j<4;j++){
        Session s(argv[1],4);
        std::string name=argv[j];
        int input[128];Vec expected(V),out(V);
        require(bool(std::ifstream(name+".i32",std::ios::binary).read((char*)input,512)),"tokens");
        require(bool(std::ifstream(name+".bin",std::ios::binary).read((char*)expected.data(),V*4)),"oracle");
        visits=0;
        forward(s,input,128,plan,out.data(),nullptr);
        require(visits==48 && !memcmp(expected.data(),out.data(),V*4),"logits or visits");
        std::cout<<"verified "<<j-2<<std::endl;
    }
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
