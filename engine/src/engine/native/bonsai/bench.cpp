// SPDX-License-Identifier: AGPL-3.0-only
#include "llama.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <vector>
#include <sys/resource.h>
using namespace std;
using Clock=chrono::steady_clock;
static double elapsed(Clock::time_point t){return chrono::duration<double,milli>(Clock::now()-t).count();}
static void check(bool b,const char *s){if(!b){cerr<<"failed "<<s<<endl;exit(1);}}
int main(int argc,char **argv){
 check(argc==4,"model, reference file, write/check");
 bool write=string(argv[3])=="write";
 check(write||string(argv[3])=="check","action");
 auto mode=(int(*)(int))dlsym(RTLD_DEFAULT,"tb_mode");
 check((mode==nullptr)==write,"backend selection");
 FILE *ref=fopen(argv[2],write?"wbx":"rb");check(ref,"reference");
 ggml_context *meta=nullptr;auto gg=gguf_init_from_file(argv[1],{true,&meta});check(gg,"metadata");
 int arch=gguf_find_key(gg,"general.architecture");check(arch>=0,"arch");
 cout<<"arch "<<gguf_get_val_str(gg,arch)<<endl;
 map<string,long> types;
 for(int i=0;i<gguf_get_n_tensors(gg);i++)types[ggml_type_name(gguf_get_tensor_type(gg,i))]++;
 for(auto &t:types)cout<<"type "<<t.first<<" "<<t.second<<endl;
 check(types["q2_0"]>0,"Q2_0 weights");gguf_free(gg);ggml_free(meta);
 llama_backend_init();
 auto p=llama_model_default_params();p.n_gpu_layers=0;p.use_extra_bufts=false;p.load_mode=LLAMA_LOAD_MODE_MMAP;
 auto begin=Clock::now();auto model=llama_model_load_from_file(argv[1],p);check(model,"load");
 auto vocab=llama_model_get_vocab(model);int nv=llama_vocab_n_tokens(vocab);
 cout<<"open "<<elapsed(begin)<<" "<<nv<<" "<<llama_model_n_layer(model)<<endl;
 auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=cp.n_ubatch=128;
 cp.n_threads=cp.n_threads_batch=4;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
 auto ctx=llama_init_from_model(model,cp);check(ctx,"context");
 constexpr int n=64,steps=16;
 vector<float> expected(nv);
 vector<llama_token> ids(8192);
 auto pass=[&](llama_token *in,int count){
 auto start=Clock::now();
 check(!llama_decode(ctx,llama_batch_get_one(in,count)),"forward");
 return elapsed(start);
 };
 int index=0;
 for(auto name:{"porto.txt","queue.txt"}){
 ifstream file(name);string text((istreambuf_iterator<char>(file)),{});
 check(llama_tokenize(vocab,text.data(),text.size(),ids.data(),ids.size(),false,false)>=n+1,"tokenize");
 if(!index){
 pass(ids.data(),n);
 pass(ids.data()+n,1);
 }
 long start=ftell(ref);
 string order=write?"S":(index?"HCCH":"CHHC");
 for(char c:order){
 if(c==' ')continue;
 check(fseek(ref,start,SEEK_SET)==0,"seek");
 auto compare=[&](void *p,size_t bytes){
 if(write){check(fwrite(p,1,bytes,ref)==bytes,"store");return;}
 check(bytes<=nv*sizeof(float)&&fread(expected.data(),1,bytes,ref)==bytes,"read");
 check(!memcmp(p,expected.data(),bytes),"bitwise mismatch");
 };
 compare(ids.data(),n*sizeof(llama_token));
 llama_memory_clear(llama_get_memory(ctx),true);
 if(mode)mode(c=='H');
 double pre=pass(ids.data(),n),decode=0;
 for(int j=0;j<=steps;j++){
 if(mode)check(mode(0)==(c=='H' && j==0),"kernel coverage");
 float *v=llama_get_logits_ith(ctx,-1);check(v,"logits");
 for(int k=0;k<nv;k++)check(isfinite(v[k]),"finite");
 llama_token tok=max_element(v,v+nv)-v;
 compare(&tok,sizeof tok);compare(v,nv*sizeof(float));
 if(j<steps)decode+=pass(&tok,1);
 }
 rusage ru{};check(!getrusage(RUSAGE_SELF,&ru),"rss");
 cout<<"verified "<<index<<" "<<c<<" "<<pre<<" "<<decode<<" "<<ru.ru_maxrss<<endl;
 }
 index++;
 }
 if(!write)check(fgetc(ref)==EOF&&!ferror(ref),"length");
 check(!fclose(ref),"close");
 llama_free(ctx);llama_model_free(model);llama_backend_free();
}
