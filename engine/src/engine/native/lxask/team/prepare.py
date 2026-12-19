# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import sys
base=Path(sys.argv[1])
s=(base/'integer_queue.inc').read_text()
assert 'size_t(cols)*32*groups' in s
s=s.replace("check(vkCreateInstance", """VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion=VK_API_VERSION_1_3;
        ci.pApplicationInfo=&app;
        check(vkCreateInstance""").replace("check(vkCreateDevice", """VkPhysicalDeviceShaderIntegerDotProductFeatures dot{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features.pNext=&dot;
        vkGetPhysicalDeviceFeatures2(gpu,&features);
        require(dot.shaderIntegerDotProduct,"packed integer dot");
        dc.pNext=&dot;
        check(vkCreateDevice""")
s=s.replace("size_t(rows)*32*groups,size_t(cols)*32*groups,size_t(rows)*cols*groups*4",
            "(1+size_t(rows)*438)*4,size_t(cols)*420*4,size_t(rows)*cols*4")
s=s.replace("cols/64,rows,banks?1:groups","cols/64,rows,1")
s=s.replace("VkFence fence{};", """VkFence fence{};
    VkQueryPool timestamps{};
    uint32_t bits=0;
    double period=0, measured=0;
    std::future<double> observer;
    Clock::time_point submitted;
    """).replace("vkGetDeviceQueue(dev,family,0,&queue);","""vkGetDeviceQueue(dev,family,0,&queue);
        bits=families[family].timestampValidBits;
        period=prop.limits.timestampPeriod;
        if(bits){
            require(bits<=64 && period>0,"timestamp format");
            VkQueryPoolCreateInfo qc{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qc.queryType=VK_QUERY_TYPE_TIMESTAMP;qc.queryCount=2;
            check(vkCreateQueryPool(dev,&qc,nullptr,&timestamps));
        }
        std::cout<<"timer "<<bits<<" "<<period<<std::endl;""")
s=s.replace("vkCmdDispatch(cmd,", """if(bits){
            vkCmdResetQueryPool(cmd,timestamps,0,2);
            vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,timestamps,0);
        }
        vkCmdDispatch(cmd,""").replace("VkMemoryBarrier barrier", """if(bits)vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps,1);
        VkMemoryBarrier barrier""")
wait="check(vkWaitForFences(dev,1,&fence,VK_TRUE,5000000000ULL));"
assert s.count(wait)==1
s=s.replace(wait,"""if(!bits){measured=observer.get();return;}
        """+wait+"""
        uint64_t ticks[2]{};
        check(vkGetQueryPoolResults(dev,timestamps,0,2,sizeof ticks,ticks,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
        uint64_t mask=UINT64_MAX>>(64-bits);
        measured=double((ticks[1]-ticks[0])&mask)*period/1e6;
        require(measured>0 && measured<5000,"timestamp range");""")
s=s.replace("check(vkQueueSubmit(queue,1,&submit,fence));","""submitted=Clock::now();
        check(vkQueueSubmit(queue,1,&submit,fence));
        if(!bits)observer=std::async(std::launch::async,[this]{
            """+wait+"""
            return ms(submitted);
        });""").replace("vkDestroyFence(dev,", """if(bits)vkDestroyQueryPool(dev,timestamps,nullptr);
        vkDestroyFence(dev,""")
Path('queue.inc').write_text(s)
s=(base/'one_planes.py').read_text()
assert '4,2304,1152' in s and '.K=2304,.N=1152' in s
Path('planes.py').write_text(s.replace('4,2304,1152','4,1536,4608').replace('.K=2304,.N=1152','.K=1536,.N=4608').replace('72 x 4 x 1152','48 x 4 x 4608'))
# Keep the provider's own per-worker phase timings. Only one call in flight.
p=Path('planes.py')
s=p.read_text()
p.write_text(s+'''
p=Path("planes.c")
s=p.read_text()
assert s.count("const int prof = mm_prof_on();")==1
s="double lx_phase[3][6];\\n"+s.replace("const int prof = mm_prof_on();","const int prof = 1;")
key="mm_prof_add_phase('u', t_submit);"
assert s.count(key)==1
s=s.replace(key,"""
        if (t->idx < 0 || t->idx >= 3) { t->ret=-1; return NULL; }
        double *p=lx_phase[t->idx];
        p[0]+=t_packA; p[1]+=t_gen; p[2]+=t_sync;
        p[3]+=t_submit; p[4]+=t_wait; p[5]+=t_read;
        """+key)
p.write_text(s)
''')
# Keep the original gapped INT8 layout and per-task completion.
snippet=Path(__file__).with_name('cache.c.inc').read_text()
with p.open('a') as f:
    f.write('snippet='+repr(snippet)+'\n')
    f.write("""
key='static void *rki_thread(void *a)'
assert s.count(key)==s.count('gen_gemm_int8(&p)')==1
s=s.replace(key,snippet+'\\n'+key).replace('gen_gemm_int8(&p)','lx_emit(&p, t->idx, ki)')
key='rki_arg arg = {.A=x,.C=planes'
assert s.count(key)==1
s=s.replace(key,'''if (sc->nt!=3) return -1;
    for (int j=0;j<3;j++)
        if (sc->w[j].nMt!=1 || sc->w[j].nNt!=1 || sc->w[j].nKt!=1536/w->group ||
            sc->w[j].Nt!=1536 || sc->w[j].Kt!=w->group) return -1;
    '''+key)
p.write_text(s)
""")
with p.open('a') as f:
    f.write("""
s=s.replace('int g1w8_planes(rocket_i8_ctx *ctx,','int g1w8_planes(int rows, rocket_i8_ctx *ctx,')
s=s.replace('ctx,"planes",4,1536,4608','ctx,"planes",rows,1536,4608').replace('.C=planes,.M=4','.C=planes,.M=rows')
i=s.index('for (int j = 0; j < nb; j++) {',s.index('int32_t *restrict ob = (int32_t *)w->out_all.ptr;'))
j=s.index('/* No FINI_BO',i)
s=s[:i]+'''extern void lx_consume(int, int, int, const int32_t *);
                    if (!direct || !gw || (Kt!=32 && Kt!=64) || nb != 1536/Kt || nsub != 1536 ||
                        M < 4 || M > 64 || w->out_slot != (size_t) M * nsub) {
                        t->ret=-1; return NULL;
                    }
                    for (int j=0;j<nb;j++)
                        if (w->bg[j]!=j || w->boff[j]!=j*w->out_slot ||
                            w->bMtile[j]!=M || w->bNtile[j]!=nsub) {
                            t->ret=-1; return NULL;
                        }
                    lx_consume(t->idx,w->n0,M,ob);
                    '''+s[j:]
p.write_text(s)
""")
# Only for the prearranged [core][group][channel][lane] source below.
with p.open('a') as f:
    f.write("""
s=s.replace("w->group!=32","(w->group!=32 && w->group!=64)").replace(".N=4608,.group=32",".N=4608,.group=w->group")
i=s.index('    int8_t *const wbase =',s.index('const int8_t *restrict Bslice = B + (size_t)ww->n0 * K;'))
j=s.index('    if (rocket_bo_fini(fd, wt)',i)
s=s[:i]+'''    if(ww->Kt==64) {
        if(K!=1536 || ww->nsub!=1536 || ww->nKt!=24 || ww->nNt!=1 || ww->Nt!=1536 ||
           ww->wt_slot!=64*1536 || wt->size<1536*1536) return -1;
'''+s[i:j]+'''    } else {
    if(K!=1536 || ww->nsub!=1536 || ww->n0%1536 ||
       ww->nKt!=48 || ww->nNt!=1 || ww->Kt!=32 || ww->Nt!=1536 ||
       ww->wt_slot!=32*1536 || wt->size<1536*1536) return -1;
    for(int ch=0;ch<1536;ch++) for(int k=0;k<32;k++)
        if(wt_idx_i8(32,ch+1,k+1)!=ch*32+k) return -1;
    memcpy(wt->ptr,Bslice,1536*1536);
    }
'''+s[j:]
p.write_text(s)
""")
