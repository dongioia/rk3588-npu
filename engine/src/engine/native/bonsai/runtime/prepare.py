# SPDX-License-Identifier: AGPL-3.0-only
"""Reuse the validated shaders and packed A76 kernel, without benchmark clocks."""
from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
# Generate the five queue layouts and both shaders. The worker has its own main.
runpy.run_path('ssm9.py')
runpy.run_path('panels.py')
with open('panel_kernel.inc','a') as f:
    f.write('\n'+(root/'pair.h').read_text()+'\n'+(root/'route.inc').read_text())
p = Path('panel_build.py')
s = p.read_text()
assert s.count('patched=Path') == 1
p.write_text(s.replace('patched=Path',r'''
import hashlib
if hashlib.sha256(src.read_bytes()).hexdigest() != '27f9516458bd4beaa24945709fd07dbc26c62245cb3245b4dae419f2caa00673':
    raise ValueError('unexpected GGML CPU source')
s=s.replace('tb_enabled==2','tb_enabled>=2')
key='    ggml_barrier(params->threadpool);'
i=s.index(key,s.index('void ggml_compute_forward_mul_mat(\n'))+len(key)
s=s[:i]+'\n'+Path('split.inc').read_text()+s[i:]
key='    struct ggml_tensor * node = cgraph->nodes[node_n];'
i=s.index(key,s.index('static int ggml_cpu_try_fuse_ops('))+len(key)
s=s[:i]+'\n'+Path('pair.inc').read_text()+s[i:]
key='static int ggml_cpu_try_fuse_ops('
s=s.replace(key,Path('recurrent.inc').read_text()+'\n'+key)
key='    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit'
assert s.count(key)==1
s=s.replace(key,'    struct ggml_tensor *tb_pending=NULL;\n'+key)
key='const int n_fused = ggml_cpu_try_fuse_ops'
assert s.count(key)==1
s=s.replace(key,"""bool done=(tb_enabled==9 || tb_enabled==10) && params.nth==4 &&
            !params.use_ref && !cplan->abort_callback && params.wdata &&
            params.wsize>=128*sizeof(block_q8_0) && tb_joint(&params,cgraph,node_n,&tb_pending);
        const int n_fused = done ? -1 : ggml_cpu_try_fuse_ops""")
s=s.replace("node_n += n_fused;\n        } else {","node_n += n_fused;\n        } else if (!done) {")
patched=Path'''))

# A fourth recorded shape shares the same coherent descriptors and packed
# weight slots. The last FFN block also runs at M=1 during generation.
def single_queue(name, shader):
    p=Path(name+'_queue.inc')
    s=p.read_text()
    def change(old,new):
        nonlocal s
        if s.count(old)!=1:
            raise ValueError(old)
        s=s.replace(old,new)
    if name=='four':
        change('slots=63','slots=65')
    if name=='down':
        change('slots=32','slots=33')
    change('recorded[3]', 'recorded[4]')
    change('VkPipeline pipeline{};', 'VkPipeline pipeline{},single{};')
    change('check(vkCreateInstance', '''VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion=VK_API_VERSION_1_1;
        ci.pApplicationInfo=&app;
        check(vkCreateInstance''')
    change('check(vkCreateDevice', '''VkPhysicalDeviceShaderIntegerDotProductFeatures dot{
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
        check(vkCreateDevice''')
    change('check(result);','''check(result);
        if(dc.enabledExtensionCount){
            sc.codeSize=sizeof(SINGLE_SPV);
            sc.pCode=SINGLE_SPV;
            check(vkCreateShaderModule(dev,&sc,nullptr,&shader));
            pcinfo.stage.module=shader;
            result=vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pcinfo,nullptr,&single);
            vkDestroyShaderModule(dev,shader,nullptr);
            check(result);
        }'''.replace('SINGLE_SPV',shader))
    change('shape<3','shape<(single?4:3)')
    change('VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);',
           'VK_PIPELINE_BIND_POINT_COMPUTE,shape==3?single:pipeline);')
    change('cols/64,8u<<shape,','cols/64,shape==3?1u:8u<<shape,')
    change('vkDestroyPipeline(dev,pipeline,nullptr);',
           'vkDestroyPipeline(dev,single,nullptr);\n        vkDestroyPipeline(dev,pipeline,nullptr);')
    if name=='four':
        change('recorded[4]', 'recorded[5]')
        change('info[1].offset=slot*prefix;', """info[1].offset=slot*prefix;
        info[1].range=slot+1<slots?2*prefix:prefix;""")
        change('require(prefix%', 'require(2*prefix<=prop.limits.maxStorageBufferRange,"pair range");\n        require(prefix%')
        change('shape<(single?4:3)', 'shape<(single?(slot+1<slots?5:4):3)')
        change('shape==3?single:pipeline', 'shape>=3?single:pipeline')
        change('cols/64,shape==3?1u:', 'shape==4?2*cols/64:cols/64,shape>=3?1u:')
    if name=='qkv':
        change('4096ULL','6144ULL')
        change('recorded[4]', 'recorded[5]')
        change('shape<(single?4:3)', 'shape<(single?5:3)')
        change('shape==3?single:pipeline','shape>=3?single:pipeline')
        change('cols/64,shape==3?1u:', 'shape==4?97u:cols/64,shape>=3?1u:')
    p.write_text(s)

for name in ('four','qkv','square','down'):
    single_queue(name,'single192' if name=='down' else 'single64')
