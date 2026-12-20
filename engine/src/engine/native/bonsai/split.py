# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the concurrent Mali and A76 gate experiment from the checked gate source."""
from pathlib import Path
src=Path(__file__).resolve().parent
s=(src/'gate.cpp').read_text()
s=s.replace('void cpu(){','void cpu(int first){').replace('for(int j=0;j<N;j++)for(int i=0;i<M;i+=4)','for(int j=first;j<N;j++)for(int i=0;i<M;i+=4)')
s=s[:s.index('extern "C"')] + s[s.index('namespace {'):]
s=s[:s.index('extern "C" void ink_reduce')]+s[s.index('int main('):]
s=s[:s.index('    bool live=')]+'''    require(std::string(argv[1])=="split","mode");
'''+s[s.index('    std::string root='):]
s=s[:s.index('    IntegerQueue gpu')]+'''    IntegerQueue small(M,576,2*B,1),medium(M,768,2*B,1),large(M,960,2*B,1);
    auto pack=[](IntegerQueue &gpu,int cols){
        auto g=(int32_t*)gpu.ptr[1];
        for(int j=0;j<cols;j++)for(int b=0;b<B;b++){
            auto &w=weights[j*B+b];
            for(int t=0;t<4;t++)memcpy(g+(5*b+t)*cols+j,w.q+4*t,4);
            float scale=w.d;memcpy(g+(5*b+4)*cols+j,&scale,4);
        }
    };
    pack(small,576);pack(medium,768);pack(large,960);
'''+s[s.index('    for(int text='): ]
s=s[:s.index('        for(int r=0;r<(live')]+'''        for(int r=0;r<13;r++)for(char m:std::string(r%2?"LMSA":"ASML")){
            std::fill(out.begin(),out.end(),NAN);
            int cols=m=='A'?0:m=='S'?576:m=='M'?768:960;
            auto &gpu=m=='S'?small:m=='M'?medium:large;
            start=Clock::now();
            if(cols){
                auto a=(int32_t*)gpu.ptr[0];
                for(int u=0;u<M*2*B;u++){
                    memcpy(a+9*u,input[u].q,32);
                    float d=input[u].d;memcpy(a+9*u+8,&d,4);
                }
                gpu.submit_work();
            }
            double submitted=ms(start);
            cpu(cols);
            double finished=ms(start);
            if(cols){
                gpu.finish_work();
                for(int i=0;i<M;i++)memcpy(out.data()+i*N,(float*)gpu.ptr[2]+i*cols,cols*4);
            }
            double total=ms(start);
            require(!memcmp(out.data(),ref.data(),out.size()*sizeof(float)),"split identity");
            std::cout<<"split "<<text<<" "<<r<<" "<<m<<" "<<total<<" "<<submitted<<" "<<finished<<std::endl;
        }
    }
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
'''
Path('split.cpp').write_text(s)
Path('split.comp').write_text((src/'gate.comp').read_text().replace('const int N=2304;', 'int N=int(gl_NumWorkGroups.x)*64;'))
# Check both initializers against all captured weight bytes before dispatch.
p=(src/'panels.inc').read_text()
fragment=p[p.index('            // Transpose'):p.index('        tb_bank[id].src')]
s=s.replace('    IntegerQueue small', '''    std::vector<W> fast(N*B);
    auto src=weights.data(),dest=fast.data();
    start=Clock::now();
    for(size_t i=0;i<weights.size();++i){
            dest[i].d=src[i].d;
'''+fragment.replace('out[i]','dest[i]').replace('.qs','.q')+'''
    double pack_time=ms(start);
    require(!memcmp(dest,panels.data(),weights.size()*sizeof(W)),"layout");
    std::cout<<"vector_setup "<<pack_time<<" "<<sizeof(W)*panels.size()<<std::endl;
    IntegerQueue small''')
Path('split.cpp').write_text(s)
