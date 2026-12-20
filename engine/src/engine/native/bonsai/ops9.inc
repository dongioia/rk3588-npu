// SPDX-License-Identifier: AGPL-3.0-only
// One graph at a time. Store per-worker intervals and serialize after the forward.
#include <stdio.h>
#include <time.h>
#define OP_CAP 8192
static int op_on;
static struct {
    int count, index[OP_CAP];
    int64_t cpu[OP_CAP];
} op_workers[4];
static struct {
    int fused;
    int64_t wall, covered, k, n, rows;
    char name[GGML_MAX_NAME], weight[GGML_MAX_NAME], rhs[GGML_MAX_NAME];
    const char *op, *type;
} op_rows[OP_CAP];

static inline int64_t op_ns(clockid_t id) {
    struct timespec t;
    GGML_ASSERT(!clock_gettime(id, &t));
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
__attribute__((visibility("default"))) void tb_profile(int);
void tb_profile(int on) {
    op_on=on;
    if(on){
        memset(op_workers,0,sizeof(op_workers));
        memset(op_rows,0,sizeof(op_rows));
    }
}
__attribute__((visibility("default"))) void tb_dump(int,int,const long long*,int);
void tb_dump(int text,int round,const long long *spans,int count) {
    GGML_ASSERT(!op_on && op_workers[0].count>0);
    FILE *f=fopen("ops.raw","a");
    GGML_ASSERT(f);
    int seen=0;
    for(int i=0;i<op_workers[0].count;i++){
        const int node=op_workers[0].index[i];
        int64_t cpu=0;
        for(int w=0;w<4;w++){
            GGML_ASSERT(op_workers[w].count==op_workers[0].count && op_workers[w].index[i]==node);
            cpu+=op_workers[w].cpu[i];
        }
        long long span=0;
        if(op_rows[i].covered){
            GGML_ASSERT(seen<count);
            span=spans[seen++];
            GGML_ASSERT(span>0 && span<=op_rows[i].wall);
        }
        GGML_ASSERT(fprintf(f,"%d\t%d\t%d\t%d\t%s\t%s\t%s\t%s\t%s\t%lld\t%lld\t%lld\t%lld\t%lld\t%lld\n",
            text,round,node,op_rows[i].fused,op_rows[i].op,op_rows[i].name,
            op_rows[i].weight,op_rows[i].rhs,op_rows[i].type,(long long)op_rows[i].k,
            (long long)op_rows[i].n,(long long)op_rows[i].rows,(long long)op_rows[i].wall,
            span,(long long)cpu)>0);
    }
    GGML_ASSERT(seen==count && !fclose(f));
}
