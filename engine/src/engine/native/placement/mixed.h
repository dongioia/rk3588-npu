// SPDX-License-Identifier: AGPL-3.0-only
// Only the fixed 18-command diagnostic. The prepacked input and weight
// addresses belong to the original product even after permutation.
extern int mix_step;

static int mix_pack(rocket_bo *rc, rocket_bo *out, rocket_task_desc *t, int step){
    const unsigned bytes=digit_cells*4;
    if(step<0 || step>5 || out->size<18*bytes ||
       out->dma_address>UINT32_MAX-18*bytes || (out->dma_address&15) ||
       rc->size<18*126*8 || rc->dma_address>UINT32_MAX-18*126*8)return -1;
    const unsigned base=out->dma_address;
#ifdef INK_RADIX8
    const int products=6, first=6*(step%3), adds=4;
#else
    const int adds=5;
    const int products=!step?18:step==5?13:8;
    const int first=step?4*(step-1):0;
#endif
    uint64_t saved[18][126],add[128];
    for(int i=0;i<18;i++){
        if(t[i].regcmd!=rc->dma_address+8*126*i || t[i].regcmd_count!=126)return -1;
        memcpy(saved[i],(uint64_t*)rc->ptr+i*126,sizeof saved[i]);
        if((uint32_t)(saved[i][125]>>16)!=29)return -1;
        saved[i][122]=0;
    }
    size_t off=0;
    for(int i=0;i<18;i++){
        const int from=(first+i)%18;
        uint64_t *v=saved[from];
        int n=126;
        if(i<products){
            int found=0;
            for(int j=0;j<122;j++)if((v[j]&65535)==0x4020){
                if((uint32_t)(v[j]>>16)!=base+from*bytes)return -1;
                v[j]=(v[j]&0xffff00000000ffffULL)|((uint64_t)(base+i*bytes)<<16);
                found++;
            }
            if(found!=1)return -1;
        }else{
            int b=(i-products)/adds,op=(i-products)%adds;
            int a=op?i-1:2*b+1,rhs=op==adds-1?2*b:a;
            v=add;
            n=digit_add(v,base+a*bytes,base+rhs*bytes,base+i*bytes,saved[0]+122);
            if(n!=61 || (uint32_t)(v[n-1]>>16)!=24)return -1;
        }
        size_t next=off+rkt_chain_words(n);
        if(next>18*126 || rkt_chain_pack_at(rc,t,i,off,i==17?off:next,v,n,
                                           i+1<products?126:61))return -1;
        if(n==61)((uint64_t*)rc->ptr)[off+n]=0;
        off=next;
    }
    return rkt_chain_verify(rc,t,18);
}

int mix_check(void){
    uint64_t storage[18*126];
    rocket_task_desc t[18]={0};
    rocket_bo out={.dma_address=0x10000000,.size=18*digit_cells*4};
    rocket_bo rc={.dma_address=0x20000000,.size=sizeof storage,.ptr=storage};
    for(int step=0;step<6;step++){
        for(int i=0;i<18;i++){
            uint64_t tmp[256]={0};
            gemm_params_t p={.m=112,.k=256,.n=768,.tasks=tmp,
                .input_iova=0x30000000+i*112*256,.weights_iova=0x40000000+i*768*256,
                .output_iova=0x10000000+i*digit_cells*4};
            if(gen_gemm_int8(&p)||p.task_count!=126||
               rkt_chain_pack(1,&rc,t,i,tmp,126,128))return -1;
        }
        if(mix_pack(&rc,&out,t,step))return -1;
    }
    return 0;
}
