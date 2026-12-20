# SPDX-License-Identifier: AGPL-3.0-only
"""Specialize the private queue as in bonsai/resident9.py."""
from pathlib import Path

p=Path("paired_queue.inc")
s=p.read_text()
def replace(old,new):
    global s
    if s.count(old)!=1:
        raise ValueError(old)
    s=s.replace(old,new)

replace('VkCommandBuffer cmd{};', '''VkCommandBuffer cmd{}, recorded[35]{};
    unsigned capacity=0;
    VkDeviceSize pitch=0;
    int *weight(unsigned slot) {
        require(slot<capacity,"weight capacity");
        return static_cast<int*>(ptr[1])+slot*(pitch/4);
    }''')
replace('for(unsigned i=0;i<3;i++){\n            require(sizes', '''capacity=1+banks;
        require(banks>0 && capacity<=35,"resident slots");
        pitch=VkDeviceSize(cols)*4*(cols==17920?252:9*groups);
        require(pitch%prop.limits.minStorageBufferOffsetAlignment==0,"bank alignment");
        sizes[1]=pitch;
        for(unsigned i=0;i<3;i++){
            require(sizes''')
replace('b.size=sizes[i];','b.size=sizes[i]*(i==1?capacity:1);')
replace('mem[i],0,sizes[i],0,&ptr[i]', 'mem[i],0,b.size,0,&ptr[i]')
replace('ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3}', 'ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3*capacity}')
replace('pi.maxSets=1;', 'pi.maxSets=capacity;')
replace('VkDescriptorSet set;', '''VkDescriptorSet sets[35]{};
        for(unsigned slot=0;slot<capacity;slot++){
        info[1].offset=slot*pitch;
        auto &set=sets[slot];''')
replace('        VkPipelineLayoutCreateInfo pc', '        }\n        VkPipelineLayoutCreateInfo pc')
replace('        VkCommandBufferAllocateInfo alloc', '''        for(unsigned slot=0;slot<capacity;slot++){
        auto &set=sets[slot];
        auto &cmd=recorded[slot];
        VkCommandBufferAllocateInfo alloc''')
replace('check(vkEndCommandBuffer(cmd));', 'check(vkEndCommandBuffer(cmd));\n        }')
replace('sizes[2]=size_t(rows)*cols*4*(cols==17920?12:1);',
        'sizes[2]=size_t(rows)*cols*4*(cols==17920?12:cols==6144 && groups==80?18:1);')
replace('sc.codeSize=sizeof(triad_spv);sc.pCode=triad_spv;', '''if(cols==6144 && groups==80){
            sc.codeSize=sizeof(mixed_spv);sc.pCode=mixed_spv;
        }else{
            sc.codeSize=sizeof(triad_spv);sc.pCode=triad_spv;
        }''')
p.write_text('#include "mixed_spv.h"\n'+s)
