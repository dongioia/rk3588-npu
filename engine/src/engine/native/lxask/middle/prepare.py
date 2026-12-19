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
if sys.argv[2:] != ["wide"]:
    sys.exit(0)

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
        if (sc->w[j].nMt!=1 || sc->w[j].nNt!=1 || sc->w[j].nKt!=48 ||
            sc->w[j].Nt!=1536 || sc->w[j].Kt!=32) return -1;
    '''+key)
p.write_text(s)
""")
