# SPDX-License-Identifier: AGPL-3.0-only
"""Isolate the signed dot instruction from the change to the loop."""
from pathlib import Path
src=Path(__file__).resolve().parent
s=(src/'../transfer/paired.comp').read_text()
s=s.replace('if(n==6144)','if(n!=17920)').replace('g<72','g<80')
Path('legacy.comp').write_text(s)
s=s[:s.index('int dot4')]+'''int dot4(int a,int b){return dotPacked4x8EXT(a,b);}
'''+s[s.index('void main'):]
Path('signed.comp').write_text(s.replace('#version 450','#version 450\n#extension GL_EXT_integer_dot_product : require'))
s=(src/'../../inkling/integer_queue.inc').read_text()
def replace(a,b):
    global s
    if s.count(a)!=1:raise ValueError(a)
    s=s.replace(a,b)
replace('int banks=0','int banks,int kind')
replace('check(vkCreateInstance','''VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion=VK_API_VERSION_1_1;
        ci.pApplicationInfo=&app;
        check(vkCreateInstance''')
replace('check(vkCreateDevice','''VkPhysicalDeviceShaderIntegerDotProductFeatures dot{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features.pNext=&dot;
        vkGetPhysicalDeviceFeatures2(gpu,&features);
        const char *ext=VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
        uint32_t num=0;
        check(vkEnumerateDeviceExtensionProperties(gpu,nullptr,&num,nullptr));
        std::vector<VkExtensionProperties> exts(num);
        check(vkEnumerateDeviceExtensionProperties(gpu,nullptr,&num,exts.data()));
        for(const auto &e:exts) if(dot.shaderIntegerDotProduct && !strcmp(ext,e.extensionName)){
            dc.enabledExtensionCount=1;
            dc.ppEnabledExtensionNames=&ext;
            dc.pNext=&dot;
        }
        require(!kind || dc.enabledExtensionCount,"no signed dot");
        check(vkCreateDevice''')
replace('sc.codeSize=sizeof(triad_spv);sc.pCode=triad_spv;', '''sc.codeSize=kind>=3?sizeof(compact_spv):kind==2?sizeof(tile_spv):kind?sizeof(dot_spv):sizeof(triad_spv);
        sc.pCode=kind>=3?compact_spv:kind==2?tile_spv:kind?dot_spv:triad_spv;''')
replace('size_t(cols)*36*groups*banks','size_t(cols)*(kind>=3?34:36)*groups*banks')
Path('dot_queue.inc').write_text(s)
s=(src/'arm.cpp').read_text()
Path('dot_model.inc').write_text(s[:s.index('static void test(')]+s[s.index('    std::string prompts'):s.index('    if(lx)')])
