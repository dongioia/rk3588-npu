# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
src=Path('refill.cpp').read_text()
a=src.index('    Reference &ref;')
b=src.index('\n};',a)
src=src[:a]+'''    Gate(Reference &r,int cols):IntegerQueue(r.M,cols,groups,2){}
    template<class Pack> void fill(const Pack &p,int cols,bool parallel){
        auto w=static_cast<int32_t*>(ptr[1]);
#pragma omp parallel for num_threads(4) if(parallel) schedule(static)
        for(int j=0;j<cols;j+=4){
#ifdef DIRECT_PACK
            memcpy(w+576*j,&p.codes[576*j*4],576*16);
            memcpy(w+576*cols+72*j,&p.multipliers[72*j],72*16);
            memcpy(w+648*cols+9*j,&p.super[9*j],9*16);
#else
            for(int g=0;g<72;g++){
                for(int q=0;q<8;q++)memcpy(w+(g*8+q)*cols+j,&p.codes[(j*576+g*32+4*q)*4],16);
                memcpy(w+(576+g)*cols+j,&p.multipliers[72*j+g*4],16);
            }
            for(int b=0;b<9;b++)memcpy(w+(648+b)*cols+j,&p.super[9*j+b*4],16);
#endif
        }
    }'''+src[b:]
src=src.replace('gpu.fill(large,','gpu.fill(big,').replace('gpu.fill(ref,','gpu.fill(small,')
Path('reuse.cpp').write_text(src)
s=Path('split.comp').read_text().replace('int H=int(gl_NumWorkGroups.x)*64;', 'int H=int(gl_NumWorkGroups.x)*64,base=j-(j%4),lane=j%4;')
s=s.replace('w[(g*8+q)*H+j]','w[base*576+g*32+q*4+lane]').replace('w[(576+g)*H+j]', 'w[576*H+base*72+g*4+lane]').replace('w[(648+b)*H+j]','w[648*H+base*9+b*4+lane]')
Path('direct.comp').write_text(s)
