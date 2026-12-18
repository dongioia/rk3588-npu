// SPDX-License-Identifier: AGPL-3.0-only
// Single-shot qualification tool. See TRIAD.md for methods and references.
#define INKLING_TRIAD
#include "stream.cpp"
#include "triad_spv.h"
#include <vulkan/vulkan.h>
#include <future>
#include <thread>


namespace {
void check(VkResult r){require(r==VK_SUCCESS,"Vulkan call");}
struct Mali {
    VkInstance instance{};
    VkPhysicalDevice gpu{};
    VkDevice dev{};
    VkQueue queue{};
    VkBuffer buf[3]{};
    VkDeviceMemory mem[3]{};
    void *ptr[3]{};
    VkDescriptorSetLayout layout{};
    VkDescriptorPool pool{};
    VkPipelineLayout pl{};
    VkPipeline pipeline{};
    VkCommandPool cp{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    Reference &ref;
    Tiles t;
    Vec result, factors=Vec(H*groups), super=Vec(H*9);
    double wait_start=0,wait_end=0;
    explicit Mali(Reference &r):ref(r),t(false,r.M),result(r.M*H){
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        check(vkCreateInstance(&ci,nullptr,&instance));
        uint32_t count=1;
        check(vkEnumeratePhysicalDevices(instance,&count,&gpu));
        require(count==1,"one GPU required");
        VkPhysicalDeviceProperties prop;
        vkGetPhysicalDeviceProperties(gpu,&prop);
        std::cout<<"gpu "<<prop.deviceName<<std::endl;
        require(prop.vendorID==0x13b5 && strstr(prop.deviceName,"G610"),"expected Mali G610");
        vkGetPhysicalDeviceQueueFamilyProperties(gpu,&count,nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu,&count,families.data());
        uint32_t family=0;
        while(family<count && !(families[family].queueFlags&VK_QUEUE_COMPUTE_BIT))++family;
        require(family<count,"compute queue");
        float priority=1;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex=family;q.queueCount=1;q.pQueuePriorities=&priority;
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dc.queueCreateInfoCount=1;dc.pQueueCreateInfos=&q;
        check(vkCreateDevice(gpu,&dc,nullptr,&dev));
        vkGetDeviceQueue(dev,family,0,&queue);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(gpu,&mp);
        VkDescriptorSetLayoutBinding bindings[3]{};
        VkDescriptorBufferInfo info[3]{};
        VkDeviceSize sizes[]={t.a.size(),t.w.size(),size_t(r.M)*H*groups*4};
        for(unsigned i=0;i<3;i++){
            require(sizes[i]<=prop.limits.maxStorageBufferRange,"storage range");
            VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            b.size=sizes[i];b.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            check(vkCreateBuffer(dev,&b,nullptr,&buf[i]));
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(dev,buf[i],&req);
            unsigned k=0;
            const auto need=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            for(;k<mp.memoryTypeCount;k++)
                if((req.memoryTypeBits&(1u<<k)) && (mp.memoryTypes[k].propertyFlags&need)==need)break;
            require(k<mp.memoryTypeCount,"coherent memory");
            VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            a.allocationSize=req.size;a.memoryTypeIndex=k;
            check(vkAllocateMemory(dev,&a,nullptr,&mem[i]));
            check(vkBindBufferMemory(dev,buf[i],mem[i],0));
            check(vkMapMemory(dev,mem[i],0,sizes[i],0,&ptr[i]));
            bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
            info[i]={buf[i],0,sizes[i]};
        }
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount=3;li.pBindings=bindings;
        check(vkCreateDescriptorSetLayout(dev,&li,nullptr,&layout));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets=1;pi.poolSizeCount=1;pi.pPoolSizes=&ps;
        check(vkCreateDescriptorPool(dev,&pi,nullptr,&pool));
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool=pool;ai.descriptorSetCount=1;ai.pSetLayouts=&layout;
        VkDescriptorSet set;
        check(vkAllocateDescriptorSets(dev,&ai,&set));
        for(unsigned i=0;i<3;i++){
            VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr.dstSet=set;wr.dstBinding=i;wr.descriptorCount=1;
            wr.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr.pBufferInfo=&info[i];
            vkUpdateDescriptorSets(dev,1,&wr,0,nullptr);
        }
        VkPipelineLayoutCreateInfo pc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pc.setLayoutCount=1;pc.pSetLayouts=&layout;
        check(vkCreatePipelineLayout(dev,&pc,nullptr,&pl));
        VkShaderModuleCreateInfo sc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sc.codeSize=sizeof(triad_spv);sc.pCode=triad_spv;
        VkShaderModule shader;
        check(vkCreateShaderModule(dev,&sc,nullptr,&shader));
        VkComputePipelineCreateInfo pcinfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pcinfo.layout=pl;pcinfo.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pcinfo.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
        pcinfo.stage.module=shader;pcinfo.stage.pName="main";
        check(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pcinfo,nullptr,&pipeline));
        vkDestroyShaderModule(dev,shader,nullptr);
        VkCommandPoolCreateInfo c{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        c.queueFamilyIndex=family;
        check(vkCreateCommandPool(dev,&c,nullptr,&cp));
        VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        alloc.commandPool=cp;alloc.commandBufferCount=1;
        check(vkAllocateCommandBuffers(dev,&alloc,&cmd));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(cmd,&begin));
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&set,0,nullptr);
        vkCmdDispatch(cmd,H/64,r.M,groups);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        check(vkEndCommandBuffer(cmd));
        VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(dev,&fc,nullptr,&fence));
        for(int j=0;j<H;j++)t.weights((char*)r.w->data+j*r.w->nb[1],j);
        for(int j=0;j<H;j++){
            for(int g=0;g<groups;g++)factors[g*H+j]=t.sub[j*groups+g];
            for(int b=0;b<9;b++)super[b*H+j]=t.block[j*9+b];
        }
        for(int g=0;g<groups;g++)for(int k=0;k<8;k++)for(int j=0;j<H;j++)
            memcpy((char*)ptr[1]+4*((g*8+k)*H+j),&t.w[(g*H+j)*width+4*k],4);
    }
    void run(Clock::time_point epoch){
        for(int i=0;i<ref.M;i++)t.activation((float*)ref.x->data+i*H,i);
        memcpy(ptr[0],t.a.data(),t.a.size());
        check(vkResetFences(dev,1,&fence));
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount=1;submit.pCommandBuffers=&cmd;
        check(vkQueueSubmit(queue,1,&submit,fence));
        wait_start=ms(epoch);
        check(vkWaitForFences(dev,1,&fence,VK_TRUE,5000000000ULL));
        wait_end=ms(epoch);
        // Contiguous columns permit four exact ARM reductions at once.
        const auto dots=static_cast<const int32_t*>(ptr[2]);
        const int stride=ref.M*H;
#pragma omp parallel for num_threads(2) schedule(static)
        for(int i=0;i<ref.M;i++){
            for(int j=0;j<H;j+=4){
                const int pos=i*H+j;
                float32x4_t sum{};
                for(int g=0;g<groups;g+=8){
                    float32x4_t pair[2]{};
                    for(int u=g;u<g+8;u++){
                        auto d=vcvtq_f32_s32(vld1q_s32(dots+u*stride+pos));
                        pair[u%2]=vfmaq_f32(pair[u%2],d,vld1q_f32(&factors[u*H+j]));
                    }
                    auto scale=vmulq_n_f32(vld1q_f32(&super[g/8*H+j]),t.act[i*groups+g]);
                    sum=vfmaq_f32(sum,vaddq_f32(pair[0],pair[1]),scale);
                }
                vst1q_f32(&result[pos],vmulq_n_f32(vmulq_n_f32(sum,0.5f),ref.factor));
            }
        }
    }
    ~Mali(){
        vkDeviceWaitIdle(dev);
        vkDestroyFence(dev,fence,nullptr);
        vkDestroyCommandPool(dev,cp,nullptr);
        vkDestroyPipeline(dev,pipeline,nullptr);
        vkDestroyPipelineLayout(dev,pl,nullptr);
        vkDestroyDescriptorPool(dev,pool,nullptr);
        vkDestroyDescriptorSetLayout(dev,layout,nullptr);
        for(int i=0;i<3;i++){
            vkUnmapMemory(dev,mem[i]);vkDestroyBuffer(dev,buf[i],nullptr);vkFreeMemory(dev,mem[i],nullptr);
        }
        vkDestroyDevice(dev,nullptr);vkDestroyInstance(instance,nullptr);
    }
};
}
int main(int argc,char **argv)try{
    if(argc!=4)return 2;
    bool rocket=std::string(argv[1])=="rocket";
    require(rocket || std::string(argv[1])=="host","mode");
    ggml_cpu_init();
    std::string dir=argv[2],out=argv[3];
    Reference n(false,(dir+"/npu.routed").c_str());
    Reference g(false,(dir+"/gpu.routed").c_str(),50);
    Reference c(false,(dir+"/cpu.routed").c_str(),48);
    auto verify=[](Reference &r,const float *p){
        require(!memcmp(r.expected.data(),p,r.expected.size()*4),"oracle mismatch");
    };
    for(auto r:{&n,&g,&c})verify(*r,r->run());
    auto begin=Clock::now();
    Mali gpu(g);
    std::cout<<"gpu_setup "<<ms(begin)<<std::endl;
    begin=Clock::now();
    Projection np(n,false,rocket);
    np.pack_cpu();
    std::vector<int32_t> partial(plane*8);
    std::cout<<"first_setup "<<ms(begin)<<std::endl;
    const float *res[3]{};
    // G: same GGML operation per expert. S and P use identical devices.
    // Warm up serially, then balance serial and parallel ordering.
    for(char mode:std::string("SGSPPSGGSPPSG")){
        double start[3]{},end[3]{};
        auto epoch=Clock::now();
        auto run=[&](int i){
            start[i]=ms(epoch);
            if(i==0)res[0]=np.run(rocket,true,partial.data(),!rocket);
            if(i==1){gpu.run(epoch);res[1]=gpu.result.data();}
            if(i==2)res[2]=c.run();
            end[i]=ms(epoch);
        };
        if(mode=='G'){
            res[0]=n.run();res[1]=g.run();res[2]=c.run();
        }else if(mode=='S'){
            run(0);run(1);run(2);
        }else{
            auto a=std::async(std::launch::async,run,0);
            auto b=std::async(std::launch::async,run,1);
            run(2);a.get();b.get();
        }
        double elapsed=ms(epoch);
        verify(n,res[0]);verify(g,res[1]);verify(c,res[2]);
        std::cout<<"round "<<mode<<" "<<elapsed;
        if(mode!='G'){
            for(int i=0;i<3;i++)std::cout<<" "<<start[i]<<" "<<end[i];
            std::cout<<" "<<gpu.wait_start<<" "<<gpu.wait_end;
            const char *names[]={"npu","gpu","cpu"};
            int rows[]={109,50,48};
            if(mode=='P')for(int i=0;i<3;i++){
                std::ofstream f(out+"/"+names[i]+".f32",std::ios::binary);
                f.write((char*)res[i],rows[i]*H*4);
                f.close();require(f.good(),"save projection");
            }
        }
        std::cout<<std::endl;
    }
    uint64_t counts[2]{};
#ifdef INKLING_ROCKET
    g1w8_ledger(counts);
#endif
    require(counts[0]==(rocket?9*3*groups:0) && counts[0]==counts[1],"ledger");
    std::cout<<"jobs "<<counts[0]<<" "<<counts[1]<<std::endl;
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
