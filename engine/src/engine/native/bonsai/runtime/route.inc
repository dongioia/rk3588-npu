// SPDX-License-Identifier: AGPL-3.0-only
// One immutable model per process. Only worker zero calls into the plugin.
typedef int (*tb_submit_fn)(int,int,const void *,const void *,float *);
static tb_submit_fn tb_submit;
static int tb_failed, tb_recover;
__attribute__((visibility("default"))) void tb_install(tb_submit_fn);
void tb_install(tb_submit_fn fn) { tb_submit = fn; }

static int tb_group(const char *name,int k,int n,int rows) {
    const int decode = (tb_enabled>=5 && tb_enabled<=10) && rows==1;
    if (!decode && rows!=32 && rows!=64 && rows!=128) return -1;
    if (k==4096 && n==12288 &&
        (strstr(name,".ffn_gate.weight") || strstr(name,".ffn_up.weight"))) return 0;
    if (!decode && (tb_enabled!=4 || rows!=64)) return -1;
    if (k==12288 && n==4096 && strstr(name,".ffn_down.weight")) return 1;
    if (k==4096 && n==8192 &&
        (strstr(name,".attn_qkv.weight") || strstr(name,".attn_q.weight"))) return 2;
    if (k==4096 && n==4096 && strstr(name,".attn_gate.weight")) return 3;
    if (k==4096 && n==4096 && strstr(name,".ssm_out.weight")) return 4;
    return -1;
}
