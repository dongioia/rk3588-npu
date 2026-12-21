// SPDX-License-Identifier: AGPL-3.0-only
// Only worker zero accounts for a node and its closing barrier.
static int rk_profile;
static long long rk_time[8];
__attribute__((visibility("default"))) void rk_measure(int stream,int profile,long long *previous);
void rk_measure(int stream,int profile,long long *previous){
    if(previous)memcpy(previous,rk_time,sizeof rk_time);
    memset(rk_time,0,sizeof rk_time);
    rk_stream=stream;
    rk_profile=profile;
}
static void rk_account(const struct ggml_tensor *node,int64_t us){
    int i=7;
    if(node->op==GGML_OP_MUL_MAT_ID)i=5;
    if(node->op==GGML_OP_MUL_MAT){
        const char *name=node->src[0]->name;
        i=!strcmp(name,"output.weight")||!strcmp(name,"token_embd.weight")?0:
          strstr(name,"ffn_gate")||strstr(name,"ffn_up")?1:
          strstr(name,"ffn_down")?2:strstr(name,"attn")?3:
          strstr(name,"ssm")?4:6;
    }
    rk_time[i]+=us;
}
