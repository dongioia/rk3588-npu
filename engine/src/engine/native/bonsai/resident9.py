# SPDX-License-Identifier: AGPL-3.0-only
"""Isolate repeated weight staging on the 9B half-width graph."""
from pathlib import Path
import runpy

change = runpy.run_path(str(Path(__file__).with_name('graph9.py')))['replace']

# Slot zero is the staging buffer. Each other slot holds one immutable prefix.
p = Path('four_queue.inc')
s = change(p.read_text(), 'VkCommandBuffer cmd{};', '''static constexpr unsigned slots=63;
    VkCommandBuffer cmd{}, recorded[slots]{};
    static constexpr VkDeviceSize prefix=6144ULL*64*5*4;
    int32_t *weight(unsigned slot){
        require(slot<slots,"weight index");
        return static_cast<int32_t*>(ptr[1])+slot*(prefix/4);
    }''')
s = change(s, 'for(unsigned i=0;i<3;i++){\n            require(sizes', '''require(cols==6144 && rows==64 && banks==1 && groups==128,"resident shape");
        require(prefix%prop.limits.minStorageBufferOffsetAlignment==0,"weight alignment");
        sizes[1]=prefix;
        for(unsigned i=0;i<3;i++){
            require(sizes''')
s = change(s, 'b.size=sizes[i];', 'b.size=sizes[i]*(i==1?slots:1);')
s = change(s, 'mem[i],0,sizes[i],0,&ptr[i]', 'mem[i],0,b.size,0,&ptr[i]')
s = change(s, 'ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3}', 'ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3*slots}')
s = change(s, 'pi.maxSets=1;', 'pi.maxSets=slots;')
s = change(s, 'VkDescriptorSet set;', '''VkDescriptorSet sets[slots]{};
        for(unsigned slot=0;slot<slots;slot++){
        info[1].offset=slot*prefix;
        auto &set=sets[slot];''')
s = change(s, '        VkPipelineLayoutCreateInfo pc', '''        }
        VkPipelineLayoutCreateInfo pc''')
s = change(s, '        VkCommandBufferAllocateInfo alloc', '''        for(unsigned slot=0;slot<slots;slot++){
        auto &set=sets[slot];
        auto &cmd=recorded[slot];
        VkCommandBufferAllocateInfo alloc''')
s = change(s, 'check(vkEndCommandBuffer(cmd));', 'check(vkEndCommandBuffer(cmd));\n        }')
p.write_text(s)

p = Path('half9.inc')
s = change(p.read_text(), 'static int width;', '''static int width;
static bool resident;
static std::map<const void*,unsigned> slots;
static size_t copied;
static uint64_t visited;
static double direct_ms;''')
start = s.index('            auto &record=')
end = s.index('            auto dst=', start)
s = s[:start] + '''            auto [it, fresh]=slots.emplace(weights,unsigned(slots.size()+1));
            unsigned slot=it->second;
            require(slot>=1 && slot<=62 && !(visited&(1ULL<<slot)),"matrix coverage");
            visited|=1ULL<<slot;
            auto &record=bank[weights];
            if(fresh || record.empty()){
                auto start=Clock::now();
                if(!resident)record.resize(64*5*cols);
                auto dest=resident?queue->weight(slot):record.data();
                const W *w=(const W*)weights;
                for(int j=0;j<cols;j++)for(int b=0;b<64;b++){
                    auto &v=w[j*64+b];
                    for(int t=0;t<4;t++)memcpy(dest+(5*b+t)*cols+j,v.q+4*t,4);
                    float d=v.d;memcpy(dest+(5*b+4)*cols+j,&d,4);
                }
                (resident?direct_ms:prepare_ms)+=elapsed(start);
            }
            if(!resident){
                memcpy(queue->weight(0),record.data(),IntegerQueue::prefix);
                copied+=IntegerQueue::prefix;
            }
            queue->cmd=queue->recorded[resident?slot:0];
''' + s[end:]
s = change(s, 'static size_t copied;', 'static size_t copied;\nstatic uint64_t initialized;')
s = change(s, 'if(fresh || record.empty()){', '''require(!fresh || record.empty(),"new matrix");
            if(resident?!(initialized&(1ULL<<slot)):record.empty()){
                if(resident)initialized|=1ULL<<slot;''')
p.write_text(s)

p = Path('panel_bench.cpp')
s = p.read_text()
s = change(s, '#include "full9.inc"', '')
i = s.index('    check(stride==12288')
s = s[:i]+'''    check(stride==12288 && cols==6144,"9B half");
    half9::run(cols,stride,w,x,out);
''' + s[s.index('}\nint main', i):]
s = change(s, '"MHGPS":"SPGHM"', '"RH":"HR"')
s = change(s, "int policy=c=='S'?0:c=='P'?2:c=='G'?3:c=='H'?4:5;", '''int policy=4;
 half9::resident=c=='R';
 half9::visited=0;
 half9::copied=0;''')
i = s.index(' check(joint::calls==')
s = s[:i]+''' check(half9::calls==62 && half9::visited==((1ULL<<63)-2),"62 distinct matrices");
 check(half9::copied==(c=='H'?62*half9::IntegerQueue::prefix:0),"weight copies");
 if(c=='R')check(half9::initialized==half9::visited,"resident bank");
 half9::calls=0;
''' + s[s.index(' for(int j=0;j<=steps;', i):]
s = change(s, 'check(!joint::calls&&!half9::calls&&!full9::calls,"CPU decode");', '''check(!half9::calls,"CPU decode");
 cout<<"copies "<<half9::copied<<endl;''')
s = change(s, ' joint::calls=0;', '')
i = s.index(' check(joint::width==')
s = s[:i]+''' check(half9::slots.size()==62 && half9::bank.size()==62,"weight bank");
 for(const auto &[key,slot]:half9::slots){
    const auto &record=half9::bank.at(key);
    check(record.size()*4==half9::IntegerQueue::prefix &&
          !memcmp(record.data(),half9::queue->weight(slot),half9::IntegerQueue::prefix),"weight identity");
 }
 cout<<"banks "<<half9::width<<" "<<half9::slots.size()<<" "<<half9::prepare_ms<<" "<<half9::direct_ms<<endl;
 half9::queue.reset();half9::bank.clear();
''' + s[s.index(' llama_free(ctx);', i):]
p.write_text(s)
