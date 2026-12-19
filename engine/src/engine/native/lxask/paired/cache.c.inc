// SPDX-License-Identifier: AGPL-3.0-only
// One resident adapter, three workers, one invocation at a time.
// Cache words, never BO mappings or fences. Each worker owns a separate bank.
typedef struct {
    uint32_t in, wt, out, length;
    uint64_t words[256];
} lx_cmd;
static lx_cmd lx_cmds[2][5][3][24][16];
uint64_t lx_hits[3], lx_misses[3];
static int lx_emit(gemm_params_t *p, int worker, int group) {
    if (worker < 0 || worker >= 3 || group < 0 || group >= 24 ||
        (p->m < 4 || p->m > 64 || (p->m & (p->m - 1))) ||
        !((p->k == 512 && p->n == 384) || (p->k == 64 && p->n == 1536)))
        return -1;
    lx_cmd *c = lx_cmds[p->k == 64][__builtin_ctz(p->m) - 2][worker][group];
    for (int j = 0; j < 16; j++) {
        if (!c[j].length) {
            int rc = gen_gemm_int8(p);
            if (rc || !p->task_count || p->task_count > 256)
                return -1;
            c[j].in = p->input_iova;
            c[j].wt = p->weights_iova;
            c[j].out = p->output_iova;
            c[j].length = p->task_count;
            memcpy(c[j].words, p->tasks, p->task_count * sizeof(uint64_t));
            lx_misses[worker]++;
            return 0;
        }
        if (c[j].in == p->input_iova && c[j].wt == p->weights_iova && c[j].out == p->output_iova) {
            p->task_count = c[j].length;
            memcpy(p->tasks, c[j].words, p->task_count * sizeof(uint64_t));
            lx_hits[worker]++;
            return 0;
        }
    }
    return -1;
}
