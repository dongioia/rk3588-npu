# SPDX-License-Identifier: AGPL-3.0-only
"""Isolated decode experiment over the T5.45 build, in a fresh directory."""
from pathlib import Path
import shutil,subprocess,sys
base=Path(__file__).resolve().parent
src=Path('stream-src').resolve()
src.mkdir()
def edit(s,a,b):
    if s.count(a)!=1:raise ValueError(a)
    return s.replace(a,b)
for name in ['arm_build.py','arm_tile.hpp','adapt.py','hook.inc','resident.py','split_build.py']:
    shutil.copyfile(base/name,src/name)
p=src/'arm_tile.hpp'
s=p.read_text()
s=edit(s,'ggml_n_dims(x)!=2','ggml_n_dims(x)>2')
s=edit(s,'static std::atomic<int> mapped{0};','static std::atomic<int> mapped{0}; static int hits;')
s+='''
extern "C" __attribute__((visibility("default"))) int rk_hits(){
    int count=rk_tile::hits;rk_tile::hits=0;return count;
}
'''
s=edit(s,'x->ne[1]<2','(x->ne[1]<2 && mode!=3)')
s=edit(s,'    if(!ith && seen.insert(w->name).second)', '''    if(rows==1){
        if(nb%2)return false;
        if(!ith)hits++;
        int begin=(n/4)*ith/nth,stop=(n/4)*(ith+1)/nth;
        auto weights=static_cast<const block_q8_0*>(w->data);
        auto a=static_cast<const block_q8_0*>(params->wdata);
        for(int i=begin;i<stop;i++)
            q8<1,true,true>(weights+4*i*nb,nb,a,static_cast<float*>(op->data)+4*i,n);
        return true;
    }
    if(!ith && seen.insert(w->name).second)''')
p.write_text(s)
p=src/'arm_build.py'
s=p.read_text()
key="target=Path('arm_mapped.c').resolve()"
code="""
replace('static int ggml_cpu_try_fuse_ops(',r'''%s
static int ggml_cpu_try_fuse_ops(''')
replace('bool paired=shared_run','''const int64_t started = !state->ith && rk_profile ? ggml_time_us() : 0;
        bool paired=shared_run''')
replace('ggml_barrier(state->threadpool);\\n        }\\n    }\\n\\n#ifdef GGML_USE_OPENMP', '''ggml_barrier(state->threadpool);
        }
        if(started)rk_account(node,ggml_time_us()-started);
    }

#ifdef GGML_USE_OPENMP''')
s=s.replace('chunk_size = 64;', 'chunk_size = rk_stream==2 ? 16 : rk_stream ? 256 : 64;')
replace('static void ggml_compute_forward_mul_mat_one_chunk(', 'static int rk_stream;\\nstatic void ggml_compute_forward_mul_mat_one_chunk(')
""" % (base/'stream_profile.inc').read_text()
p=src/'split_build.py'
p.write_text(edit(p.read_text(),'fragment+key','fragment+'+repr(code)+'+key'))
subprocess.run([sys.executable,'-IB',src/'split_build.py',sys.argv[1]],check=True)
