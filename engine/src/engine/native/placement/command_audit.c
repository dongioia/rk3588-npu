// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only. No device mappings, ioctls, model data or captured commands.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "npu_matmul.h"
#include "rocket_chain.h"
#include "rocket_fanout.h"
#define I8_BATCH ROCKET_FANOUT_BATCH
#include "digit_chain.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"audit failed at %d\n",__LINE__);return 1; } } while (0)
static unsigned mesa_fetch(unsigned words) {
    // rkt_ml.c pads the half count after subtracting the four tail words.
    return (((words-4)/2)+1u)&~1u;
}
static uint32_t val(uint64_t op) { return (uint32_t)(op>>16); }
static int inspect(rocket_bo *rc, rocket_task_desc *t, int n, int report) {
    unsigned unaligned=0,different=0,rdma=0,dpu=0,gemm=0;
    for(int i=0;i<n;i++){
        unsigned words=t[i].regcmd_count;
        uint64_t off=t[i].regcmd-rc->dma_address;
        CHECK(words>=4 && words<=128 && off%16==0 && off<=rc->size-8*words);
        uint64_t *v=(uint64_t *)((uint8_t*)rc->ptr+off);
        uint64_t *tail=v+words-4;
        unsigned en=val(tail[3]);
        CHECK(en==((n==18 || i%7<2)?29:24));
        CHECK(tail[2]==(0x41ULL<<48) && (tail[3]>>48)==0x81 && (tail[3]&65535)==8);
        if(en==29)gemm=words;else dpu=words;
        unsigned p=0,q=0;
        for(unsigned j=0;j<words-4;j++){
            if((v[j]&65535)==0x4004)p=val(v[j]);
            if((v[j]&65535)==0x5004)q=val(v[j]);
        }
        CHECK(p==14 && q==14);
        rdma++;
        if(i==n-1){CHECK(tail[0]==0);continue;}
        unsigned next=t[i+1].regcmd_count;
        CHECK((tail[0]>>48)==0x101 && (tail[0]&65535)==16);
        CHECK((tail[1]>>48)==0x101 && (tail[1]&65535)==20);
        CHECK(val(tail[0])==t[i+1].regcmd && val(tail[0])-t[i].regcmd==((words+1)/2)*16);
        CHECK(val(tail[1])==(next+1)/2-1);
        unaligned+=val(tail[0])%64!=0;
        different+=val(tail[1])!=mesa_fetch(next);
    }
    CHECK(gemm==126 && (n==18 || dpu==61));
    CHECK(different==(n==18?0:45));
    if(report)printf("commands %d gemm_words %u ew_words %u pointers %u links %d off64 %u amounts_different %u\n",
                     n,gemm,dpu,rdma,n-1,unaligned,different);
    return 0;
}
static unsigned dirty(const uint64_t *buf,const rocket_task_desc *t, uint64_t base){
    unsigned count=0;
    for(int i=0;i<63;i++)if(t[i].regcmd_count%2){
        size_t pad=(t[i].regcmd-base)/8+t[i].regcmd_count;
        count+=buf[pad]!=0;
    }
    return count;
}
#include "isolation.inc"
int main(void){
    static uint64_t buf[63*128],ref[63*128],g[18][128];
    rocket_bo out={.dma_address=0x10000000,.size=63*digit_cells*4};
    rocket_bo rc={.dma_address=0x20000000,.size=sizeof(buf),.ptr=buf};
    rocket_task_desc t[63]={0};
    // Same shape shares command space. The three-block control uses its own context.
    // V, L, C, E, then E in deliberately nonzero storage.
    for(int pass=0;pass<5;pass++){
        int n=(pass==1 || pass==2)?18:63;
        if(pass==4)memset(buf,0xa5,sizeof(buf));
        unsigned words=0;
        for(int i=0;i<18;i++){
            uint64_t tmp[256]={0};
            gemm_params_t p={.m=112,.k=256,.n=768,.tasks=tmp,
                .input_iova=0x30000000+i*112*256,
                .weights_iova=0x40000000+i*768*256,
                .output_iova=0x10000000+i*digit_cells*4};
            CHECK(!gen_gemm_int8(&p) && p.task_count<=128 && p.task_count>=4);
            CHECK(!i || words==p.task_count);
            words=p.task_count;
            memcpy(g[i],tmp,words*8);
        }
        if(n==18){
            int chained=pass==2;
            for(int i=0;i<n;i++) CHECK(!rkt_chain_pack(chained,&rc,t,i,g[i],words,128));
            if(!chained)continue;
            rkt_chain_seal(1,&rc,n,words);
        }else CHECK(!digit_pack(&rc,&out,t,g,words));
        CHECK(!rkt_chain_verify(&rc,t,n));
        CHECK(!inspect(&rc,t,n,pass==0 || pass==2));
        CHECK(!pointers(&rc,t,n,pass==0 || pass==2));
        if(pass==0)CHECK(!replay(&rc,t));
        if(n==63)for(unsigned a=2;a<=8;a*=4)for(unsigned e=0;e<=1;e++)
            CHECK(!geometry(&rc,t,a,e,pass==0));
        if(n==63){
            unsigned pads=dirty(buf,t,rc.dma_address);
            printf("pass %d nonzero_padding %u\n",pass,pads);
            CHECK(!pads);
        }
        if(pass==0)memcpy(ref,buf,sizeof(buf));
        if(pass>=3)for(int i=0;i<n;i++){
            size_t j=(t[i].regcmd-rc.dma_address)/8;
            CHECK(!memcmp(ref+j,buf+j,rkt_chain_words(t[i].regcmd_count)*8));
        }
    }
    // A changed half-word must fail the padding check even with intact links.
    size_t pad=(t[2].regcmd-rc.dma_address)/8+t[2].regcmd_count;
    buf[pad]=1;
    CHECK(dirty(buf,t,rc.dma_address)==1);
    CHECK(!rkt_chain_verify(&rc,t,63));
    puts("repeat: identical active words and padding");
    puts("negative: padding change detected with valid links");
    return 0;
}
