// SPDX-License-Identifier: AGPL-3.0-only
// Fixed Inkling IQ3_XXS fixture. INT32 EW from rk_npu_i8_dpu_chain.cpp
// (add_body) and rk_npu_moe_regs.h (middle_body) in this tree.
#pragma once
extern int ink_mode;
enum { digit_cells=112*768, digit_steps=63 };

static int digit_add(uint64_t *v, uint32_t a, uint32_t b, uint32_t out,
                     const uint64_t *tail) {
    int n=0;
    const uint32_t c=767, stride=112*16;
#define EMIT(t,r,x) v[n++]=((uint64_t)(t)<<48)|((uint64_t)(uint32_t)(x)<<16)|(r)
#define D(r,x) EMIT(0x1001,r,x)
#define R(r,x) EMIT(0x2001,r,x)
    D(0x4004,14); D(0x400c,0x1e5); D(0x4010,(4u<<29)|(4u<<26)|4); D(0x4014,0);
    D(0x4020,out); D(0x4024,stride); D(0x4030,111); D(0x4034,0); D(0x4038,0);
    D(0x403c,(c<<16)|c); D(0x4040,0x53); D(0x4044,0); D(0x4048,0); D(0x404c,0);
    D(0x4050,2); D(0x4054,0); D(0x4058,c); D(0x405c,111);
    D(0x4060,0x53); D(0x4064,0); D(0x4068,0); D(0x406c,0);
    D(0x4070,0x10c203c0); D(0x4074,0); D(0x4078,1); D(0x407c,0);
    D(0x4080,0); D(0x4084,1); D(0x4088,0); D(0x40c0,stride); D(0x40c4,0);
    for(uint32_t r=0x4090;r<0x40b0;r+=4) D(r,0);
    R(0x5004,14); R(0x500c,111); R(0x5010,0); R(0x5014,c);
    R(0x5018,a); R(0x501c,0); R(0x5020,0); R(0x5028,0); R(0x502c,0);
    R(0x5034,0x4000000c); R(0x5038,b); R(0x5040,stride);
    R(0x5044,0x27881); R(0x5048,0); R(0x504c,0); R(0x5064,0);
    R(0x5068,0x01010101); R(0x506c,0);
#undef D
#undef R
#undef EMIT
    memcpy(v+n,tail,4*sizeof(*v));
    v[n+3]=(tail[3]&0xffff00000000ffffULL)|(24ULL<<16);
    return n+4;
}

// Keep each destination distinct until the entire chain has retired.
static int digit_pack(rocket_bo *rc, rocket_bo *out, rocket_task_desc *tasks,
                      uint64_t gemm[][128], int words) {
    const size_t bytes=digit_cells*sizeof(int32_t);
    const int slots=digit_steps;
    uint64_t base=out->dma_address;
    if(words<4 || words>128 || (base&15) || base>UINT32_MAX-slots*bytes ||
       out->size<slots*bytes || rc->size<63*128*8 || I8_BATCH<63)return -1;
    const uint64_t *tail=gemm[0]+words-4;
    if(tail[0] || (tail[1]&65535)!=0x14 || (tail[2]>>48)!=0x41 ||
       (tail[3]&65535)!=8 || (uint32_t)(tail[3]>>16)!=0x1d)return -1;
    uint64_t add[128];
    int dw=digit_add(add,0,0,0,tail);
    size_t off=0;
    for(int i=0;i<63;i++){
        int block=i/7, op=i%7;
        int dst=i;
        uint32_t addr=base+dst*bytes;
        uint64_t *v=add;
        int count=op<2?words:dw;
        if(op<2){
            v=gemm[2*block+op];
            int hits=0;
            for(int j=0;j<words-4;j++)if((v[j]&65535)==0x4020){
                if((uint32_t)(v[j]>>16)!=base+(2*block+op)*bytes)return -1;
                v[j]=(v[j]&0xffff00000000ffffULL)|((uint64_t)addr<<16);
                hits++;
            }
            if(hits!=1)return -1;
        }else{
            int prev=i-1;
            int rhs=op==6?i-6:prev;
            if(prev==dst || rhs==dst)return -1;
            digit_add(v,base+prev*bytes,base+rhs*bytes,addr,tail);
        }
        size_t next=off+rkt_chain_words(count);
        if(rkt_chain_pack_at(rc,tasks,i,off,i==62?off:next,v,count,
                             op==0 || op==6?words:dw))return -1;
        // A 128-bit fetch covers two words. A previous command may have
        // written into the unused half of the last pair on this same BO.
        if(count&1){
            if(next!=off+count+1 || next>rc->size/sizeof(uint64_t))return -1;
            ((uint64_t *)rc->ptr)[off+count]=0;
        }
        off=next;
    }
    return rkt_chain_verify(rc,tasks,63);
}

// Exercise the pinned emitter and all links without mapping a device.
// These synthetic addresses are never submitted.
int ink_chain_check(void) {
    uint64_t commands[18][128], storage[63*128];
    rocket_task_desc tasks[63]={0};
    rocket_bo out={.dma_address=0x10000000,.size=63*digit_cells*4};
    rocket_bo rc={.dma_address=0x20000000,.size=sizeof(storage),.ptr=storage};
    {
        int words=0;
        for(int i=0;i<18;i++){
            uint64_t temp[256]={0};
            gemm_params_t p={.m=112,.k=256,.n=768,.tasks=temp,
                .input_iova=0x30000000+i*112*256,
                .weights_iova=0x40000000+i*768*256,
                .output_iova=0x10000000+i*digit_cells*4};
            if(gen_gemm_int8(&p) || p.task_count<4 || p.task_count>128 ||
               (i && p.task_count!=words))return -1;
            words=p.task_count;
            memcpy(commands[i],temp,words*8);
        }
        if(digit_pack(&rc,&out,tasks,commands,words))return -1;
    }
    return 0;
}
