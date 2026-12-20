# SPDX-License-Identifier: AGPL-3.0-only
"""Build a standalone Vulkan gate test using the same queue and A76 control."""
from pathlib import Path
src = Path(__file__).resolve().parent

def change(s, before, after):
    if s.count(before) != 1:
        raise ValueError(before)
    return s.replace(before, after)

q = (src.parent/'inkling'/'integer_queue.inc').read_text()
q = change(q, 'VkPipeline pipeline{};', 'VkPipeline pipelines[4]{};')
q = change(q, 'VkCommandBuffer cmd{};', 'VkCommandBuffer commands[4]{}, cmd{};')
q = change(q, '        VkShaderModuleCreateInfo sc', '''
        const auto &lim=prop.limits;
        std::cout<<"limits "<<lim.maxComputeWorkGroupSize[0]<<" "<<lim.maxComputeWorkGroupInvocations
                 <<" "<<lim.maxComputeWorkGroupCount[0]<<" "<<lim.maxComputeWorkGroupCount[1]<<std::endl;
        require(lim.maxComputeWorkGroupSize[0]>=128 && lim.maxComputeWorkGroupInvocations>=128 &&
                lim.maxComputeWorkGroupCount[0]>=72 && lim.maxComputeWorkGroupCount[1]>=64,"limits");
        VkCommandPoolCreateInfo poolinfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolinfo.queueFamilyIndex=family;
        check(vkCreateCommandPool(dev,&poolinfo,nullptr,&cp));
        for(int variant=0;variant<4;variant++){
        unsigned width=variant==0?32:variant==2?128:64;
        auto &pipeline=pipelines[variant];
        auto &cmd=commands[variant];
        VkShaderModuleCreateInfo sc''')
q = change(q, 'sc.codeSize=sizeof(triad_spv);sc.pCode=triad_spv;', '''
        sc.codeSize=width==32?sizeof(code32):width==128?sizeof(code128):sizeof(code64);
        sc.pCode=width==32?code32:width==128?code128:code64;''')
q = q[:q.index('        VkCommandPoolCreateInfo c{')] + q[q.index('        VkCommandBufferAllocateInfo alloc'):]
q = change(q, 'cmd,cols/64,rows,banks?1:groups);', '''cmd,cols/width,rows,1);
        if(variant==3){
            VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
            b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            b.srcQueueFamilyIndex=b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
            b.buffer=buf[2];b.size=sizes[2];
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                                 0,0,nullptr,1,&b,0,nullptr);
        }else{''')
q = change(q, '        check(vkEndCommandBuffer(cmd));','        }\n        check(vkEndCommandBuffer(cmd));\n        }')
q = change(q, 'vkDestroyPipeline(dev,pipeline,nullptr);',
           'for(auto p:pipelines)vkDestroyPipeline(dev,p,nullptr);')
s = (src/'gate.cpp').read_text()
s = s[:s.index('extern "C" {')] + s[s.index('namespace {'):s.index('#if defined(BONSAI_MEMORY)')]
s = change(s, '#include "triad_spv.h"', '\n'.join(f'#include "code{i}.h"' for i in [32,64,128]))
s = change(s, '#include "integer_queue.inc"', q)
gate = (src/'gate.cpp').read_text()
s += 'int main(int argc,char **argv){\n    if(argc!=2)return 2;\n'
s += gate[gate.index('    std::string root='):gate.index('    std::array<void*,B>')].replace('argv[2]', 'argv[1]')
s += gate[gate.index('    for(int text='):gate.index('#ifdef BONSAI_MEMORY',gate.index('    for(int text='))]
s += '''        for(int r=0;r<5;r++)for(char m:std::string((text+r)%2?"3210A":"A0123")){
            std::fill(out.begin(),out.end(),NAN);
            if(m!='A'){
                gpu.cmd=gpu.commands[m-'0'];
                std::fill_n(static_cast<float*>(gpu.ptr[2]),out.size(),NAN);
            }
            start=Clock::now();
            if(m=='A')cpu();
            else{
'''
s += gate[gate.index('                auto a=(int32_t*)gpu.ptr'):gate.index("            if(m!='A'&&m!='V')")]
s += '            double elapsed=ms(start);\n'
s += gate[gate.index('            int bad=0;'):gate.index('    if(ctx){')]
s += '}\n'
with Path('groups.cpp').open('x') as out:
    out.write(s)
