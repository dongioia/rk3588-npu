// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "s02_kv_layout.hpp"
#include "transport.hpp"
#include <cerrno>
#include <functional>

namespace s02 {
// Allocation and CPU access only. No dependency on decode arming or on the
// shadow bridge. Destroy this view-owner before its exclusive T1 Domain.
class KvStorage {
    using Bo=rocket_t1::Bo;
    using Domain=rocket_t1::Domain;
    using Profile=rocket_t1::Profile;
    using Access=rocket_t1::Access;
    struct SlotBos { Bo* key=nullptr; Bo* value=nullptr; };
    Domain& domain_;
    const KvLayout layout_;
    std::array<SlotBos,3> bo_{};
    int length_=0;
    bool failed_=false;

    template<class F>
    int access(Access mode,Profile* profile,F&& fn) {
        struct Held { Bo* bo; size_t bytes; };
        std::array<Held,6> held{};
        unsigned n=0;
        const auto close=[&](int rc){
            while(n){const auto entry=held[--n];const int end=domain_.end(*entry.bo,entry.bytes,profile);if(!rc)rc=end;}
            if(rc)failed_=true;
            return rc;
        };
        if(failed_) return -EIO;
        std::array<uint16_t*,3> k{},v{};
        try {
            for(unsigned s=0;s<layout_.slots;++s) {
                const auto& l=layout_.slot(s);
                const auto begin=[&](Bo* bo,size_t words,uint16_t*& out){
                    const int rc=domain_.begin(*bo,mode,words*2,profile);
                    if(!rc){held[n++]={bo,words*2};out=static_cast<uint16_t*>(bo->data());}
                    return rc;
                };
                int rc=begin(bo_[s].key,l.key_words,k[s]);
                if(!rc)rc=begin(bo_[s].value,l.value_words,v[s]);
                if(rc)return close(rc);
            }
            std::invoke(std::forward<F>(fn),k,v);
        }catch(...){(void)close(-ECANCELED);throw;}
        return close(0);
    }
    int update(bool reset,int count,const uint16_t* k,const uint16_t* v,Profile* profile){
        const int first=reset?0:length_;
        const int rc=write_at(reset,first,count,k,v,profile);
        if(!rc)length_=first+count;
        return rc;
    }
public:
    // Engine owners keep authoritative length, bounds and epoch together.
    int write_at(bool reset,int first,int count,const uint16_t* k,const uint16_t* v,Profile* profile=nullptr){
        if(failed_)return -EIO;
        if(first<0 || first>layout_.capacity || (reset && first) || count<0 ||
           count>layout_.capacity-first || (count && (!k || !v)))return -EINVAL;
        if(!reset && !count)return 0;
        if(domain_.threaded()){
            const int rc=domain_.dispatch((1u<<layout_.slots)-1,profile,[&](unsigned s,Profile* local){
                const auto& l=layout_.slot(s);
                const auto& b=bo_[s];
                const size_t kb=l.key_words*2,vb=l.value_words*2;
                if(int e=domain_.begin(*b.key,Access::write,kb,local))return e;
                int status=domain_.begin(*b.value,Access::write,vb,local);
                if(!status){
                    try {
                        std::array<uint16_t*,3> km{},vm{};
                        km[s]=static_cast<uint16_t*>(b.key->data());
                        vm[s]=static_cast<uint16_t*>(b.value->data());
                        if(reset){
                            std::fill_n(km[s],l.key_words,uint16_t(0));
                            std::fill_n(vm[s],l.value_words,uint16_t(0));
                        }
                        layout_.write_rows(km,vm,first,count,k,v,int(s));
                    }catch(...){status=-EIO;}
                    const int end=domain_.end(*b.value,vb,local);
                    if(!status)status=end;
                }
                const int end=domain_.end(*b.key,kb,local);
                return status?status:end;
            });
            if(rc)failed_=true;
            return rc;
        }
        return access(Access::write,profile,[&](const auto& km,const auto& vm){
            if(reset) for(unsigned s=0;s<layout_.slots;++s) {
                std::fill_n(km[s],layout_.slot(s).key_words,uint16_t(0));
                std::fill_n(vm[s],layout_.slot(s).value_words,uint16_t(0));
            }
            layout_.write_rows(km,vm,first,count,k,v);
        });
    }
    KvStorage(Domain& domain,int heads,int dim,int tile,int capacity,unsigned slots,Profile* profile=nullptr)
        :domain_(domain),layout_(heads,dim,tile,capacity,slots) {
        for(unsigned s=0;s<layout_.slots;++s){
            const auto& l=layout_.slot(s);
            bo_[s]={&domain_.create(s,uint32_t(l.key_words*2)),&domain_.create(s,uint32_t(l.value_words*2))};
        }
        if(load(0,nullptr,nullptr,profile))throw std::runtime_error("T1 KV initialize");
    }
    KvStorage(const KvStorage&)=delete;
    KvStorage& operator=(const KvStorage&)=delete;
    const KvLayout& layout() const{return layout_;}
    int length() const{return length_;}
    int load(int count,const uint16_t* k,const uint16_t* v,Profile* p=nullptr){return update(true,count,k,v,p);}
    int append(int count,const uint16_t* k,const uint16_t* v,Profile* p=nullptr){return update(false,count,k,v,p);}
    // Matches the non-LUT CPU-softmax cache: rows past the visible length
    // are masked. A later append overwrites every affected native layout.
    int truncate(int count){
        if(failed_)return -EIO;
        if(count<0 || count>length_)return -EINVAL;
        length_=count;return 0;
    }
    rocket_t1::Relocation key(int head,int origin,int rows,size_t word)const{
        if(failed_ || origin<0 || origin%16 || rows<=0 || rows%16 || origin>layout_.capacity || rows>layout_.capacity-origin)
            throw std::invalid_argument("T1 K DMA extent");
        const auto view=layout_.key(head);
        return {bo_[view.slot].key,(view.offset+size_t(origin)*layout_.dim)*2,size_t(rows)*layout_.dim*2,word};
    }
    rocket_t1::Relocation value(int head,int block,int width,size_t word)const{
        if(failed_)throw std::invalid_argument("T1 V DMA invalid");
        const auto view=layout_.value(head,block,width);
        return {bo_[view.slot].value,view.offset*2,view.words*2,word};
    }
    template<class F>
    int read(Profile* profile,F&& fn){
        return access(Access::read,profile,[&](const auto& k,const auto& v){
            std::array<const uint16_t*,3> kb{},vb{};
            std::copy(k.begin(),k.end(),kb.begin());std::copy(v.begin(),v.end(),vb.begin());
            std::invoke(std::forward<F>(fn),layout_,kb,vb);
        });
    }
};
} // namespace s02
