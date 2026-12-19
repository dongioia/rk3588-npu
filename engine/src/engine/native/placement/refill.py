# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
src=Path('split.cpp').read_text()
s=src.replace('t(false,r.M){','''t(false,r.M){}
    void fill(Reference &r,int cols,bool parallel){''').replace('        for(int j=0;j<cols;j++){','''#pragma omp parallel for num_threads(4) if(parallel) schedule(static)
        for(int j=0;j<cols;j++){''')
s=s.replace('{1408,1024,1664}','{1024}').replace('for(char mode:std::string("DHDHHDDHHDHDDHHDDH"))','''for(int round=0;round<10;round++)for(char mode:std::string(round%2?"PHDS":"SDHP"))''')
s=s.replace('            auto t=Clock::now();','''            if(mode=='S'||mode=='P')gpu.fill(large,cols,true);
            auto t=Clock::now();
            if(mode=='P'||mode=='S')gpu.fill(ref,cols,mode=='P');
            double load=ms(t);''').replace("if(mode=='H'){","if(mode!='D'){")
s=s.replace('<<merge<<std::endl','<<merge<<" "<<load<<std::endl')
Path('refill.cpp').write_text(s)
