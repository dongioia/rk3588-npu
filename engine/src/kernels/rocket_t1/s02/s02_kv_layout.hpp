// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace s02 {
// Offsets are in FP16 words, relative to the owning slot's K or V BO.
class KvLayout {
public:
    struct View { unsigned slot; size_t offset, words; };
    struct Slot { int first=0, heads=0; size_t key_words=0,value_words=0; };
    const int heads, dim, tile, capacity, blocks;
    const unsigned slots;
private:
    std::array<Slot,3> slots_{};
    std::array<unsigned,32> owner_{};
    std::vector<size_t> v_width_base_;
    size_t v_block_words_=0;
    static constexpr size_t max_words=(UINT32_MAX-4095u)/2;
    static size_t add(size_t a,size_t b) {
        if(a>max_words || b>max_words-a) throw std::overflow_error("T1 KV BO extent");
        return a+b;
    }
    static size_t mul(size_t a,size_t b) {
        if(b && a>max_words/b) throw std::overflow_error("T1 KV BO extent");
        return a*b;
    }
    static int block_count(int cap,int tile) {
        if(tile<32 || tile>4096 || tile%32 || cap<32 || cap%32)
            throw std::invalid_argument("T1 KV capacity/tile");
        return (cap-1)/tile+1;
    }
    size_t key_head_words() const { return size_t(capacity)*dim; }
    unsigned owner(int head) const {
        if(head<0 || head>=heads) throw std::out_of_range("T1 KV head");
        return owner_[head];
    }
public:
    KvLayout(int h,int d,int t,int c,unsigned s)
        :heads(h),dim(d),tile(t),capacity(c),blocks(block_count(c,t)),slots(s) {
        if(h<1 || h>32 || d<32 || d%32 || d>4096 || !s || s>3 || s>unsigned(h))
            throw std::invalid_argument("T1 KV geometry");
        const auto head_key=mul(c,d);
        // Full extent precedes compact extents; offsets are independent of
        // current logical length so rollback never changes a sealed binding.
        v_width_base_.resize(tile/32+1);
        v_block_words_=mul(size_t(dim+32),tile);
        for(int width=32;width<tile;width+=32) {
            v_width_base_[width/32]=v_block_words_;
            v_block_words_=add(v_block_words_,mul(dim+32,width));
        }
        const auto head_value=mul(blocks,v_block_words_);
        int first=0;
        for(unsigned slot=0;slot<slots;++slot) {
            const int count=h/int(slots)+(slot<unsigned(h%int(slots)));
            slots_[slot]={first,count,mul(count,head_key),mul(count,head_value)};
            std::fill_n(owner_.begin()+first,count,slot);
            first+=count;
        }
    }
    const Slot& slot(unsigned index) const { return slots_.at(index); }
    View key(int head) const {
        const unsigned s=owner(head);
        const auto size=key_head_words();
        return {s,size_t(head-slots_[s].first)*size,size};
    }
    View value(int head,int block,int width) const {
        const unsigned s=owner(head);
        if(block<0 || block>=blocks || width<32 || width>tile || width%32)
            throw std::out_of_range("T1 KV block/tail view");
        return {s,(size_t(head-slots_[s].first)*blocks+block)*v_block_words_+v_width_base_[width/32],
            size_t(dim+32)*width};
    }
    static size_t k_index(int dim,int pos,int ch) {
        return ((size_t(pos/16)*(dim/32)+ch/32)*16+pos%16)*32+ch%32;
    }
    static size_t v_index(int width,int pos,int ch) {
        return ((size_t(ch/16)*(width/32)+pos/32)*16+ch%16)*32+pos%32;
    }
    // k_base/v_base are actual slot mappings with write leases open. Sources
    // are logical head-major rows, not another BO. No layout reads another.
    void write_rows(const std::array<uint16_t*,3>& k_base,const std::array<uint16_t*,3>& v_base,
                    int first,int count,const uint16_t* k,const uint16_t* v,int only=-1) const {
        if(first<0 || count<0 || first>capacity || count>capacity-first || (count && (!k || !v)))
            throw std::invalid_argument("T1 KV update range");
        for(unsigned s=0;s<slots;++s) if((only<0 || unsigned(only)==s) && (!k_base[s] || !v_base[s]))
            throw std::invalid_argument("T1 KV update mapping");
        const int begin=only<0?0:slot(unsigned(only)).first;
        const int end=only<0?heads:begin+slot(unsigned(only)).heads;
        for(int h=begin;h<end;++h) {
            const auto kv=key(h);
            auto* kd=k_base[kv.slot]+kv.offset;
            for(int r=0;r<count;++r) {
                const int pos=first+r,block=pos/tile,inner=pos%tile;
                const size_t source=(size_t(h)*count+r)*dim;
                for(int ch=0;ch<dim;ch+=32)
                    std::copy_n(k+source+ch,32,kd+k_index(dim,pos,ch));
                const auto pack=[&](int width) {
                    const auto view=value(h,block,width);
                    auto* dst=v_base[view.slot]+view.offset;
                    for(int ch=0;ch<dim;++ch) dst[v_index(width,inner,ch)]=v[source+ch];
                    dst[v_index(width,inner,dim)]=0x3c00;
                };
                for(int width=(inner/32+1)*32;width<tile;width+=32) pack(width);
                pack(tile);
            }
        }
    }
};
} // namespace s02
