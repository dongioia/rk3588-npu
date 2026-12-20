# SPDX-License-Identifier: AGPL-3.0-only
"""Build a standalone CPU/Mali width sweep in a fresh directory."""
from pathlib import Path

src = Path(__file__).resolve().parent

def change(s, before, after):
    if s.count(before) != 1:
        raise ValueError(before)
    return s.replace(before, after)

# Keep the same four dot lanes for each row in the vector.
shader = (src / "pair_rows.comp").read_text()
shader = shader.replace("vec2", "vec4").replace("i=2*", "i=4*")
for k in ("u+8", "p"):
    offset = k[0] + "+stride" + k[1:]
    shader = change(shader, f"x[{k}],x[{offset}]",
                    f"x[{k}],x[{offset}],x[{k}+2*stride],x[{k}+3*stride]")
shader = change(shader, "y[(i+1)*N+j]=sum.y;", """y[(i+1)*N+j]=sum.y;
    y[(i+2)*N+j]=sum.z;
    y[(i+3)*N+j]=sum.w;""")
Path("quad.comp").write_text(shader)

q = (src.parent / "inkling/integer_queue.inc").read_text()
q = change(q, "VkCommandBuffer cmd{};", "VkCommandBuffer cmd{}, recorded[16]{};")
q = change(q, "VkPipeline pipeline{};", "VkPipeline kernels[3]{};")
q = change(q, "        VkShaderModuleCreateInfo sc", """
        const auto &lim=prop.limits;
        require(lim.maxComputeWorkGroupInvocations>=64 && lim.maxComputeWorkGroupSize[0]>=64 &&
                lim.maxComputeWorkGroupCount[0]>=36 && lim.maxComputeWorkGroupCount[1]>=64,"limits");
        for(int k=0;k<3;k++){
        auto &pipeline=kernels[k];
        VkShaderModuleCreateInfo sc""")
q = change(q, "sc.codeSize=sizeof(triad_spv);sc.pCode=triad_spv;", """
        sc.codeSize=k==0?sizeof(gate_spv):k==1?sizeof(pair_rows_spv):sizeof(quad_spv);
        sc.pCode=k==0?gate_spv:k==1?pair_rows_spv:quad_spv;""")
q = change(q, "check(result);", "check(result);\n        }")
q = change(q, "        VkCommandBufferAllocateInfo alloc", """
        for(unsigned id=1;id<sizeof(paths)/sizeof(paths[0]);id++){
        auto &cmd=recorded[id];
        int k=paths[id].kernel;
        auto pipeline=kernels[k];
        VkCommandBufferAllocateInfo alloc""")
q = change(q, "cmd,cols/64,rows,banks?1:groups", "cmd,paths[id].n/64,rows>>k,1")
q = change(q, "check(vkEndCommandBuffer(cmd));", "check(vkEndCommandBuffer(cmd));\n        }")
q = change(q, "vkDestroyPipeline(dev,pipeline,nullptr);",
           "for(auto p:kernels)vkDestroyPipeline(dev,p,nullptr);")

s = (src / "gate.cpp").read_text()
s = s[:s.index('extern "C"')] + s[s.index('namespace {'):s.index('#if defined(BONSAI_MEMORY)')]
s = change(s, '#include "triad_spv.h"', '''#include "gate.h"
#include "pair_rows.h"
#include "quad.h"
#include <time.h>
struct Path { int kernel,n; };
constexpr Path paths[]={
    {0,0},{0,768},{1,768},{1,896},{1,960},{1,1024},{1,1088},{1,1152},
    {1,1280},{1,2304},{2,960},{2,1024},{2,1088},{2,1152},{2,1280},{2,2304}
};
static_assert(sizeof(paths)/sizeof(Path)==16);
long long cost(){
    timespec t;
    if(clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t))std::abort();
    return t.tv_sec*1000000000LL+t.tv_nsec;
}''')
s = change(s, '#include "integer_queue.inc"', q)
s = change(s, 'void cpu(){', 'void cpu(int first){')
s = change(s, 'for(int j=0;j<N;j++)for(int i=0;i<M;i+=4)',
           'for(int j=first;j<N;j++)for(int i=0;i<M;i+=4)')
gate = (src / "gate.cpp").read_text()
s += 'int main(int argc,char **argv){\n    if(argc!=2)return 2;\n'
s += gate[gate.index('    std::string root='):gate.index('    std::array<void*,B>')].replace('argv[2]', 'argv[1]')
s += gate[gate.index('    for(int text='):gate.index('#ifdef BONSAI_MEMORY',gate.index('    for(int text='))]
s += """
        for(int r=0;r<13;r++)for(int t=0;t<16;t++){
            int id=((text+r)%2)?15-t:t;
            int n=paths[id].n;
            std::fill(out.begin(),out.end(),NAN);
            if(n){
                gpu.cmd=gpu.recorded[id];
                std::fill_n(static_cast<float*>(gpu.ptr[2]),out.size(),NAN);
            }
            auto c=cost();
            start=Clock::now();
            if(n){
"""
s += gate[gate.index('                auto a=(int32_t*)gpu.ptr'):gate.index('                gpu.dispatch(start);')]
s += """
                gpu.submit_work();
            }
            double submitted=ms(start);
            if(n<N)cpu(n);
            double ready=ms(start);
            if(n){
                gpu.finish_work();
                auto y=static_cast<float*>(gpu.ptr[2]);
                for(int i=0;i<M;i++)memcpy(out.data()+i*N,y+i*N,n*4);
            }
            double wall=ms(start);
            c=cost()-c;
            require(!memcmp(out.data(),ref.data(),out.size()*4),"identity");
            std::cout<<"compare "<<text<<" "<<r<<" "<<id<<" "<<wall<<" "<<c<<" "
                     <<submitted<<" "<<ready<<" 0"<<std::endl;
        }
    }
}
"""
with Path("balance.cpp").open("x") as f:
    f.write(s)
