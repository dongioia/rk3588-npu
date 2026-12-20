// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "llama.h"
#include <algorithm>
#include <string>
#include <vector>

// One immutable model, adapter, template and execution setup per session.
// This session exclusively owns the contents of sequence zero. Recreate
// it when changing any of the above. No cross-user or on-disk state.
class LxPrefix {
    llama_memory_t memory;
    std::string system;
    std::vector<llama_token> prompt;
public:
    explicit LxPrefix(llama_context *ctx):memory(llama_get_memory(ctx)) {}
    LxPrefix(const LxPrefix&)=delete;
    LxPrefix& operator=(const LxPrefix&)=delete;

    LxPrefix& operator=(LxPrefix&&)=default;

    // Call before prefill. Forget the entry until the entire request succeeds.
    int begin(const std::string &key,const llama_token *ids,int n,bool reuse){
        int keep=0;
        if(reuse && n>=64 && n<=128 && prompt.size()>=64 && prompt.size()<=128 &&
           system==key &&
           llama_memory_seq_pos_min(memory,0)==0 &&
           llama_memory_seq_pos_max(memory,0)>=int(prompt.size())-1){
            while(keep<n-2 && keep<int(prompt.size()) && ids[keep]==prompt[keep])++keep;
        }
        prompt.clear();
        if(keep && llama_memory_seq_rm(memory,0,keep,-1) &&
           llama_memory_seq_pos_min(memory,0)==0 &&
           llama_memory_seq_pos_max(memory,0)==keep-1)return keep;
        llama_memory_clear(memory,true);
        return 0;
    }
    void commit(const std::string &key,const llama_token *ids,int n){
        system=key;
        prompt.assign(ids,ids+n);
    }
};

// The private graph harness serializes requests in a single process.
class LxTiledSuffix {
    void (*set)(bool);
public:
    explicit LxTiledSuffix(void (*fn)(bool)):set(fn){set(true);}
    ~LxTiledSuffix(){set(false);}
    LxTiledSuffix(const LxTiledSuffix&)=delete;
    LxTiledSuffix& operator=(const LxTiledSuffix&)=delete;
};
