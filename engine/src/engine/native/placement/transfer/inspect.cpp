// SPDX-License-Identifier: AGPL-3.0-only
// Report storage and input geometry without reading any tensor data.
#include "ggml.h"
#include "gguf.h"
#include <map>
#include <cstdio>
#include <string>

int main(int argc,char **argv) {
    if (argc!=2) return 1;
    ggml_context *ctx=nullptr;
    auto g=gguf_init_from_file(argv[1],{true,&ctx});
    if (!g || !ctx) return 1;
    std::map<std::string,int> counts;
    for (auto p=ggml_get_first_tensor(ctx);p;p=ggml_get_next_tensor(ctx,p)) {
        std::string name=p->name;
        if (name.find("blk.")!=0) continue;
        auto dot=name.find('.',4);
        if (dot==std::string::npos) continue;
        auto role=name.substr(dot+1);
        if (role!="attn_gate.weight" && role!="attn_qkv.weight" &&
            role!="attn_q.weight" && role!="attn_k.weight" && role!="attn_v.weight" &&
            role!="ffn_gate_up_exps.weight" && role!="ffn_gate.weight" &&
            role!="ffn_up.weight") continue;
        auto key=role+" "+ggml_type_name(p->type);
        for (int j=0;j<3;j++) key+=" "+std::to_string(p->ne[j]);
        ++counts[key];
    }
    for (auto &item:counts) std::printf("%s %d\n",item.first.c_str(),item.second);
    gguf_free(g);
    ggml_free(ctx);
    return counts.empty();
}
