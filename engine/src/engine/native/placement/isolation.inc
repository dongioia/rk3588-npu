// SPDX-License-Identifier: AGPL-3.0-only
// CPU fixture only. Never pass the extra word or simulated counts to Rocket.
static int geometry(const rocket_bo *src, const rocket_task_desc *t,
                    unsigned align, unsigned extra, int report) {
    uint64_t image[63*128]={0};
    rocket_bo dst={.ptr=image,.size=sizeof image,.dma_address=0x20000000};
    rocket_task_desc tasks[63]={0};
    size_t off=0;
    for(int i=0;i<63;i++){
        unsigned n=t[i].regcmd_count;
        const uint64_t *in=(const uint64_t*)src->ptr+(t[i].regcmd-src->dma_address)/8;
        uint64_t tmp[128]={0};
        unsigned count=n+(n==61?extra:0);
        memcpy(tmp,in,(n-4)*8);
        memcpy(tmp+count-4,in+n-4,32);
        tmp[count-4]=0;
        size_t next=(off+count+align-1)/align*align;
        CHECK(next<=sizeof image/8);
        unsigned follow=i==62?count:t[i+1].regcmd_count;
        CHECK(!rkt_chain_pack_at(&dst,tasks,i,off,i==62?off:next,tmp,count,
                                 follow+(follow==61?extra:0)));
        off=next;
    }
    CHECK(!rkt_chain_verify(&dst,tasks,63));
    unsigned miss=0,shorter=0;
    for(int i=0;i<63;i++){
        const uint64_t *in=(const uint64_t*)src->ptr+(t[i].regcmd-src->dma_address)/8;
        unsigned n=t[i].regcmd_count,m=tasks[i].regcmd_count;
        size_t at=(tasks[i].regcmd-dst.dma_address)/8;
        size_t end=i==62?off:(tasks[i+1].regcmd-dst.dma_address)/8;
        const uint64_t *p=image+at;
        CHECK(at%align==0 && end>=at+m && end-at-m<align);
        CHECK(!memcmp(p,in,(n-4)*8) && !memcmp(p+m-2,in+n-2,16));
        for(unsigned j=n-4;j<m-4;j++)CHECK(!p[j]);
        for(size_t j=at+m;j<end;j++)CHECK(!image[j]);
        if(i==62){CHECK(!p[m-4]);break;}
        unsigned len=tasks[i+1].regcmd_count;
        CHECK(val(p[m-4])==tasks[i+1].regcmd);
        CHECK(val(p[m-3])==(len-1)/2);
        miss+=val(p[m-4])%64!=0;
        // Interpret the alternative amount only under the provider's rule.
        unsigned span=2*(mesa_fetch(len)+1);
        CHECK(span==(len==61?58:len));
        shorter+=span<len;
    }
    CHECK(miss==(align==8?0:47) && shorter==(extra?0:45));
    if(report)printf("alignment %u ew_words %u slot_bytes %zu off64 %u short_under_local_rule %u\n",
                     align*8,61+extra,off*8,miss,shorter);
    return 0;
}

// Track explicit writes. A set difference is a possible inherited value,
// not evidence that the hardware reads that register or retains its value.
static int pointers(const rocket_bo *src,const rocket_task_desc *t,int n,int report){
    unsigned char seen[2][0x2000]={{0}};
    unsigned count[2]={0};
    for(int i=0;i<n;i++){
        const uint64_t *v=(const uint64_t*)src->ptr+(t[i].regcmd-src->dma_address)/8;
        unsigned end=t[i].regcmd_count-4,ew=val(v[end+3])==24;
        unsigned d=0,r=0,bypass=0;
        unsigned char current[0x2000]={0};
        for(unsigned j=0;j<end;j++){
            unsigned reg=v[j]&65535;
            CHECK(reg!=0x1004 && reg!=0x3004);
            if(reg==0x4004 || reg==0x5004){
                CHECK(val(v[j])==14);
                if(reg==0x4004)d++;else r++;
            }
            if(reg==0x4070)bypass=(val(v[j])>>7)&1;
            if(reg>=0x4000 && reg<0x6000)current[reg-0x4000]=1;
        }
        CHECK(d==1 && r==1);
        CHECK(!ew || bypass);
        if(!count[ew]++)memcpy(seen[ew],current,sizeof current);
        else CHECK(!memcmp(seen[ew],current,sizeof current));
    }
    CHECK(count[0]==18 && count[1]==(unsigned)n-18);
    if(n==63)for(unsigned j=0;j<sizeof seen[0];j++){
        if(j>=0x100 && j<=0x12c && j%4==0)CHECK(seen[0][j] && !seen[1][j]);
        else CHECK(seen[0][j]==seen[1][j]);
    }
    if(report){
        printf("commands %d explicit_pointer_writes CNA 0 CORE 0 DPU %d RDMA %d clear 0\n",n,n,n);
        if(n==63)for(unsigned k=0;k<2;k++){
            printf("offsets_only_in_%s",k?"ew":"product");
            for(unsigned j=0;j<sizeof seen[0];j++)
                if(seen[k][j] && !seen[1-k][j])printf(" %04x",0x4000+j);
            puts("");
        }
    }
    return 0;
}

// Conditional model. Advance once per explicit pointer write. Check all
// initial DPU/RDMA phases separately, including opposite starting phases.
// Compare common offsets on entry to the first product of each chain.
static int replay(const rocket_bo *src,const rocket_task_desc *t){
    for(unsigned unit=4;unit<=5;unit++){
        uint32_t bank[2][1024],first[1024];
        unsigned char common[1024]={0};
        unsigned base=unit<<12;
        for(unsigned start=0;start<2;start++){
            memset(bank,0xa5,sizeof bank);
            unsigned phase=start;
            for(int step=0;step<126;step++){
                int i=step%63;
                const uint64_t *v=(const uint64_t*)src->ptr+(t[i].regcmd-src->dma_address)/8;
                unsigned toggle=0;
                for(unsigned j=0;j<t[i].regcmd_count-4;j++){
                    unsigned reg=v[j]&65535;
                    if(reg>>12!=unit)continue;
                    CHECK(!(reg&3));
                    if(reg==base+4){toggle++;continue;}
                    if(reg>=0x4100 && reg<=0x412c)continue;
                    unsigned k=(reg-base)/4;
                    if(!step)common[k]=1;
                    bank[phase][k]=val(v[j]);
                }
                CHECK(toggle==1);
                if(!step)memcpy(first,bank[phase],sizeof first);
                if(step==63)for(unsigned k=0;k<1024;k++)
                    if(common[k])CHECK(first[k]==bank[phase][k]);
                phase^=1;
                if(step==55 || step==125)CHECK(phase==start);
                if(step==62)CHECK(phase!=start);
            }
        }
        printf("conditional unit %u starts 0,1 phase_flip_after_56 0 after_63 1 after_126 0 first_common_values_equal 1\n",unit);
    }
    return 0;
}
