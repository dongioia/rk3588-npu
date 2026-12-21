// SPDX-License-Identifier: AGPL-3.0-only
// Full prefill only. One caller, one GGML pool. Worker 0 owns the mark array.
#include "ggml-cpu.h"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <ctime>
#include <cstdint>
#include <chrono>
#include <vector>
#include <string>
#include <array>
#include <algorithm>
#include <cstring>

namespace {
struct Stamp {
    int first,last;
    int64_t wall,cpu;
};
Stamp now8(int first=-1,int last=-1){
    timespec w{},c{};
    if(clock_gettime(CLOCK_MONOTONIC,&w)||clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&c))std::abort();
    return {first,last,w.tv_sec*1000000000LL+w.tv_nsec,c.tv_sec*1000000000LL+c.tv_nsec};
}
bool profile=false;
Stamp marks[2048];
int used=0,steps=0;
ggml_tensor *route_ids=nullptr;
struct Node {
    int step,layer;
    std::string op,weight,type;
    int64_t wall,cpu;
};
std::vector<Node> nodes;
int counts[48][128];
ggml_status measured(ggml_cgraph *g,ggml_cplan *plan,int layer,int section){
    if(!profile)return ggml_graph_compute(g,plan);
    int index=steps++;
    if(index>=98 || section!=(index==0?0:index==97?3:2-index%2))std::abort();
    used=0;
    auto prev=now8();
    auto result=ggml_graph_compute(g,plan);
    auto finish=now8();
    if(result!=GGML_STATUS_SUCCESS || !used)std::abort();
    // The final node may lack an internal barrier. Include the pool join.
    marks[used-1].wall=finish.wall;
    marks[used-1].cpu=finish.cpu;
    for(int i=0;i<used;i++){
        auto cur=marks[i];
        if(cur.first<=prev.last || cur.last<cur.first || cur.last>=ggml_graph_n_nodes(g))std::abort();
        auto n=ggml_graph_node(g,cur.first);
        std::string op=ggml_op_desc(n),name=ggml_get_name(n),weight="-",type="-";
        if(cur.first!=cur.last)op+="+fused";
        if(name=="gate.route"||name=="gate.arm"||name=="down.pack"||name=="down.arm"){
            op=name;
            type=op[0]=='g'?"iq3_xxs":"nvfp4";
        }else if(n->op==GGML_OP_MUL_MAT || n->op==GGML_OP_MUL_MAT_ID){
            auto a=n->src[0];
            type=ggml_type_name(a->type);
            std::string label=ggml_get_name(a);
            if(label.find("blk.")==0)label=label.substr(label.find('.',4)+1);
            if(label.size()>7 && label.substr(label.size()-7)==".weight")weight=label.substr(0,label.size()-7);
        }
        nodes.push_back({index,layer,op,weight,type,cur.wall-prev.wall,cur.cpu-prev.cpu});
        prev=cur;
    }
    if(section==2){
        if(!route_ids || route_ids->ne[0]!=8 || route_ids->ne[1]!=128 || route_ids->type!=GGML_TYPE_I32)std::abort();
        auto &hist=counts[index/2-1];
        std::fill_n(hist,128,0);
        for(int i=0;i<128;i++)for(int j=0;j<8;j++){
            int32_t id;
            memcpy(&id,(char*)route_ids->data+i*route_ids->nb[1]+j*route_ids->nb[0],4);
            if(unsigned(id)>=128 || ++hist[id]>128)std::abort();
        }
        route_ids=nullptr;
    }
    return result;
}
}
extern "C" __attribute__((visibility("default"))) void ink_stamp(int first,int last){
    if(!profile)return;
    if(used>=2048)std::abort();
    marks[used++]=now8(first,last);
}

#define INKLING_ADAPTIVE
#define ggml_graph_compute(g,p) measured(g,p,layer,section)
#include "graph.cpp"
#undef ggml_graph_compute

namespace {
Vec hidden;
int seen;
void save8(int slot,const float *src,int n){
    require(slot>=0 && slot<48 && seen<48 && n==128*H,"state");
    memcpy(hidden.data()+seen++*n,src,n*4);
}
void dump8(int text,int rep){
    require(steps==98,"profile steps");
    std::ofstream out("p"+std::to_string(text)+std::to_string(rep)+".csv");
    for(auto &r:nodes)
        out<<r.step<<','<<r.layer<<','<<r.op<<','<<r.weight<<','<<r.type<<','<<r.wall<<','<<r.cpu<<'\n';
    out.close();require(out.good(),"profile");
    std::ofstream hist("h"+std::to_string(text)+std::to_string(rep)+".csv");
    for(auto &row:counts){
        int freq[129]{};
        for(int n:row)++freq[n];
        for(int i=0;i<=128;i++)hist<<freq[i]<<(i==128?'\n':',');
    }
    hist.close();require(hist.good(),"histogram");
}
}
int main(int argc,char **argv)try{
    if(argc!=4)return 2;
    bool stock=std::string(argv[3])=="stock";
    require(stock || std::string(argv[3])=="trace","mode");
    Session s(argv[1],4);
    require(!ink_cache(&s,256),"cache");
    unsigned char plan[96];
    for(int i=0;i<48;i++){
        int p=i<6?i:i>=42?i-24:6+(i-6)%12;
        plan[2*i]=p;plan[2*i+1]=i>=18&&i<42?i+6:p;
    }
    hidden.resize(48*128*H);
    Vec expected(hidden.size()),z(V),gold(V);
    nodes.reserve(25000);
    for(int text=0;text<2;text++){
        std::string prefix=std::string(argv[2])+(text?"/garden":"/chart");
        std::string states="local"+std::to_string(text)+".bin";
        int ids[128];
        require(bool(std::ifstream(prefix+".i32",std::ios::binary).read((char*)ids,512)),"ids");
        require(bool(std::ifstream(prefix+".bin",std::ios::binary).read((char*)gold.data(),V*4)),"oracle");
        if(!stock)require(bool(std::ifstream(states,std::ios::binary).read((char*)expected.data(),expected.size()*4)),"baseline");
        int rep=0;
        for(char m:std::string(stock?"S":text?"WPAAP":"WAPPA")){
            std::cout<<"enter "<<text<<" "<<m<<std::endl;
            ink_reset(&s);
            nodes.clear();steps=seen=0;
            profile=m=='P'||m=='W';
            double times[4];
            auto start=now8();
            int rc=ink_run(&s,ids,128,plan,z.data(),save8,times);
            auto end=now8();
            require(!rc && seen==48 && !memcmp(gold.data(),z.data(),V*4),"logits");
            if(stock)require(bool(std::ofstream(states,std::ios::binary).write((char*)hidden.data(),hidden.size()*4)),"states");
            else require(!memcmp(expected.data(),hidden.data(),hidden.size()*4),"state mismatch");
            if(m=='P')dump8(text,rep++);
            if(m=='W')require(steps==98 && !nodes.empty(),"missing callbacks");
            std::cout<<"exact "<<text<<" "<<m<<" "<<end.wall-start.wall<<" "<<end.cpu-start.cpu
                     <<" "<<nodes.size()<<std::endl;
        }
    }
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
