// SPDX-License-Identifier: AGPL-3.0-only
// One serial graph. The future gate destination may still hold live data.
static float tb_gate[4096];

static bool tb_matrix(const struct ggml_tensor *d, const struct ggml_tensor *x,
                      int n, const char *suffix) {
    if (d->op!=GGML_OP_MUL_MAT || d->src[1]!=x ||
        !(d->flags & GGML_TENSOR_FLAG_COMPUTE) || d->type!=GGML_TYPE_F32 ||
        d->ne[0]!=n || ggml_nelements(d)!=n || !ggml_is_contiguous(d)) return false;
    const struct ggml_tensor *w=d->src[0];
    return w->type==GGML_TYPE_Q2_0 && w->ne[0]==4096 && w->ne[1]==n &&
           ggml_nelements(w)==4096*n && ggml_is_contiguous(w) && strstr(w->name,suffix);
}

static bool tb_joint(struct ggml_compute_params *p, const struct ggml_cgraph *g,
                     int i, struct ggml_tensor **pending) {
    struct ggml_tensor *d=g->nodes[i];
    int t=p->ith;
    if (*pending) {
        if (*pending!=d) return false;
        memcpy((float*)d->data+t*1024,tb_gate+t*1024,1024*sizeof(float));
        *pending=NULL;
        ggml_barrier(p->threadpool);
        ggml_compute_forward_mul_mat_scale(p,d);
        return true;
    }
    if (tb_failed || !tb_submit || d->op!=GGML_OP_MUL_MAT) return false;
    struct ggml_tensor *x=d->src[1];
    if (!tb_matrix(d,x,8192,".attn_qkv.weight") || x->type!=GGML_TYPE_F32 ||
        x->ne[0]!=4096 || ggml_nelements(x)!=4096 || !ggml_is_contiguous(x) ||
        type_traits_cpu[GGML_TYPE_Q2_0].vec_dot_type!=GGML_TYPE_Q8_0) return false;
    for (int j=i+1;j<g->n_nodes && j<=i+128;j++) {
        struct ggml_tensor *a=g->nodes[j];
        if (tb_matrix(a,x,4096,".attn_gate.weight")) {
            *pending=a;
            break;
        }
    }
    if (!*pending) return false;
    struct tb_pair pair={{d->src[0]->data,(*pending)->src[0]->data},{d->data,tb_gate}};
    const block_q2_0 *bank[]={tb_panels(d->src[0]),tb_panels((*pending)->src[0])};
    block_q8_0 *q=p->wdata;
    type_traits_cpu[GGML_TYPE_Q8_0].from_float((float*)x->data+1024*t,q+32*t,1024);
    ggml_barrier(p->threadpool);
    bool sent=!t && tb_submit(6,1,&pair,q,NULL);
    for (int j=0;j<2;j++) {
        int n=4096>>j;
        for (int c=n+t*n/4;c<n+(t+1)*n/4;c++)
            tb_fast(4096,1,pair.output[j]+c,2*n,bank[j]+64*c,(char*)q,0);
    }
    if (!t) tb_recover=!sent || !tb_submit(6,1,&pair,q,pair.output[0]);
    ggml_barrier(p->threadpool);
    if (tb_recover || tb_enabled==10) {
        for (int j=0;j<2;j++) {
            int n=4096>>j;
            for (int c=t*n/4;c<(t+1)*n/4;c++) {
                float ref;
                tb_fast(4096,1,&ref,1,bank[j]+64*c,(char*)q,0);
                if (tb_recover) pair.output[j][c]=ref;
                else GGML_ASSERT(!memcmp(&ref,pair.output[j]+c,sizeof(ref)));
            }
        }
        if (!t && tb_recover) tb_failed=1;
        ggml_barrier(p->threadpool);
    }
    ggml_compute_forward_mul_mat_scale(p,d);
    return true;
}
