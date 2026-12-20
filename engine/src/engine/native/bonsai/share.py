# SPDX-License-Identifier: AGPL-3.0-only
"""Adapt the isolated chain benchmark in its fresh build directory."""
from pathlib import Path

def edit(name, pairs):
    p = Path(name)
    s = p.read_text()
    for old, new in pairs:
        if s.count(old) != 1:
            raise ValueError((name, old))
        s = s.replace(old, new)
    p.write_text(s)

edit('planes.c', [
    ('nsub!=768 || nb!=nG', '(nsub!=768 && nsub!=192 && nsub!=64) || nsub*3!=N || nb!=nG'),
    ('64*768 || w->n0%768', '64*nsub || w->n0%nsub'),
    ('w->n0>=2304', 'w->n0>=N'),
    ('int ink_fit(int groups,int span)', 'int fit_width(int groups,int span,int width)'),
    ('rki_nstep(2304,3)', 'rki_nstep(width,3)'),
    ('cols==768 && tiles', 'cols*3==width && tiles'),
    ('int ink_plan(int groups)', '''int ink_fit(int groups,int span) {
    return fit_width(groups,span,2304) && fit_width(groups,span,576) && fit_width(groups,span,192);
}
int ink_plan(int groups)'''),
    ('span*n,2304,w,&sc', 'span*n,w->N,w,&sc'),
    ('sc->w[j].Nt!=768', 'sc->w[j].Nt*3!=w->N'),
    ('.K=span*n,.N=2304', '.K=span*n,.N=w->N')])

edit('integer_queue.inc', [
    ('VkPipeline pipeline{};', 'VkPipeline pipelines[2]{};'),
    ('VkCommandBuffer cmd{};', 'VkCommandBuffer cmd{}, commands[5]{};'),
    ('        VkShaderModuleCreateInfo sc', '''        require(rows==64 && cols==2304 && prop.limits.maxComputeWorkGroupInvocations>=64 &&
                prop.limits.maxComputeWorkGroupSize[0]>=64 && prop.limits.maxComputeWorkGroupCount[0]>=36 &&
                prop.limits.maxComputeWorkGroupCount[1]>=64,"compute limits");
        for(int pair=0;pair<2;pair++){
        auto &pipeline=pipelines[pair];
        VkShaderModuleCreateInfo sc'''),
    ('sc.codeSize=sizeof(triad_spv);sc.pCode=triad_spv;', '''sc.codeSize=pair?sizeof(pair_spv):sizeof(triad_spv);
        sc.pCode=pair?pair_spv:triad_spv;'''),
    ('check(result);','check(result);\n        }'),
    ('        VkCommandBufferAllocateInfo alloc', '''        constexpr int widths[]={2304,2304,768,1728,2112};
        for(int id=0;id<5;id++){
        auto &cmd=commands[id];
        auto pipeline=pipelines[id!=0];
        VkCommandBufferAllocateInfo alloc'''),
    ('cmd,cols/64,rows,banks?1:groups', 'cmd,widths[id]/64,id?rows/2:rows,1'),
    ('check(vkEndCommandBuffer(cmd));','check(vkEndCommandBuffer(cmd));\n        }'),
    ('vkDestroyPipeline(dev,pipeline,nullptr);','for(auto p:pipelines)vkDestroyPipeline(dev,p,nullptr);')])

edit('lanes.inc', [
    ('char mode;', 'char mode;\nint slice;'),
    ('j<768','j<slice'), ('4*h*768','4*h*slice'), ('l*768*M','l*slice*M'),
    ('first>=N||first%768','first>=3*slice||first%slice'),
    ("if(mode=='t'){lanes<true>(first,p);", "if(mode=='t'){lanes<true>(N-3*slice+first,p);")])

p = Path('gate.cpp')
s = p.read_text()
s = s[:s.index('    std::array<void*,B>')] + '''
#include "share.inc"
''' + s[s.index('    uint64_t counts[2]{};'):]
p.write_text(s)
edit('gate.cpp', [
    ('#include "triad_spv.h"', '#include "triad_spv.h"\n#include "pair_spv.h"'),
    ('void cpu(){','void cpu(int first){'),
    ('for(int j=0;j<N;j++)for(int i=0;i<M;i+=4)', 'for(int j=first;j<N;j++)for(int i=0;i<M;i+=4)')])
