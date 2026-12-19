// SPDX-License-Identifier: AGPL-3.0-only
void check(VkResult r){require(r==VK_SUCCESS,"Vulkan call");}
struct IntegerQueue {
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
    double wait_start=0,wait_end=0;
    IntegerQueue() = default;
    IntegerQueue(const IntegerQueue &) = delete;
    IntegerQueue &operator=(const IntegerQueue &) = delete;
    IntegerQueue(int rows,int cols,int groups,int banks=0):IntegerQueue(){
        require(cols>0 && cols%64==0 && rows>0 && groups>0,"dispatch dimensions");
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        check(vkCreateInstance(&ci,nullptr,&instance));
        uint32_t count=1;
        check(vkEnumeratePhysicalDevices(instance,&count,&gpu));
        require(count==1,"one GPU required");
        VkPhysicalDeviceProperties prop;
        vkGetPhysicalDeviceProperties(gpu,&prop);
#ifndef INKLING_PLACE
        std::cout<<"gpu "<<prop.deviceName<<std::endl;
#endif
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
        VkDeviceSize sizes[]={size_t(rows)*32*groups,size_t(cols)*32*groups,size_t(rows)*cols*groups*4};
        if(banks){sizes[0]=size_t(rows)*36*groups+4;sizes[1]=size_t(cols)*36*groups*banks;sizes[2]=size_t(rows)*cols*4;}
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
        auto result=vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pcinfo,nullptr,&pipeline);
        vkDestroyShaderModule(dev,shader,nullptr);
        check(result);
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
        vkCmdDispatch(cmd,cols/64,rows,banks?1:groups);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        check(vkEndCommandBuffer(cmd));
        VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(dev,&fc,nullptr,&fence));
    }
    void submit_work(){
        check(vkResetFences(dev,1,&fence));
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount=1;submit.pCommandBuffers=&cmd;
        check(vkQueueSubmit(queue,1,&submit,fence));
    }
    void finish_work(){

        check(vkWaitForFences(dev,1,&fence,VK_TRUE,5000000000ULL));
    }
    void dispatch(Clock::time_point epoch){
        submit_work();
        wait_start=ms(epoch);
        finish_work();
        wait_end=ms(epoch);
    }
    ~IntegerQueue(){
        if(!dev){if(instance)vkDestroyInstance(instance,nullptr);return;}
        vkDeviceWaitIdle(dev);
        vkDestroyFence(dev,fence,nullptr);
        vkDestroyCommandPool(dev,cp,nullptr);
        vkDestroyPipeline(dev,pipeline,nullptr);
        vkDestroyPipelineLayout(dev,pl,nullptr);
        vkDestroyDescriptorPool(dev,pool,nullptr);
        vkDestroyDescriptorSetLayout(dev,layout,nullptr);
        for(int i=0;i<3;i++){
            if(ptr[i])vkUnmapMemory(dev,mem[i]);
            vkDestroyBuffer(dev,buf[i],nullptr);vkFreeMemory(dev,mem[i],nullptr);
        }
        vkDestroyDevice(dev,nullptr);vkDestroyInstance(instance,nullptr);
    }
};
