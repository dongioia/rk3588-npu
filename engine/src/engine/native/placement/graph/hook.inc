// SPDX-License-Identifier: AGPL-3.0-only
// Private qualification backend. One model, serial graphs, no adapters.
typedef int (*shared_fn)(const struct ggml_tensor *,const struct ggml_tensor *,
                         const void *,float *,float *);
static shared_fn shared_run;
static float future[10240];
static int joined;
__attribute__((visibility("default"))) void install_pair(shared_fn);
void install_pair(shared_fn fn) { shared_run=fn; }

static bool candidate(const struct ggml_tensor *d, const struct ggml_tensor *x,
                      int n, const char *suffix) {
    if(d->op!=GGML_OP_MUL_MAT || d->src[1]!=x || !(d->flags&GGML_TENSOR_FLAG_COMPUTE) ||
       d->type!=GGML_TYPE_F32 || d->ne[0]!=n || ggml_nelements(d)!=n ||
       !ggml_is_contiguous(d))return false;
    const struct ggml_tensor *w=d->src[0];
    return w->ne[0]==x->ne[0] && w->ne[1]==n && ggml_nelements(w)==n*x->ne[0] &&
           ggml_is_contiguous(w) && strstr(w->name,suffix);
}
static bool shared_step(struct ggml_compute_params *p, const struct ggml_cgraph *g,
                        int i, struct ggml_tensor **pending){
    struct ggml_tensor *d=g->nodes[i];
    if(*pending){
        if(*pending!=d)return false;
        if(!p->ith)memcpy(d->data,future,d->ne[0]*sizeof(float));
        *pending=NULL;
        ggml_barrier(p->threadpool);
        ggml_compute_forward_mul_mat_scale(p,d);
        return true;
    }
    if(d->op!=GGML_OP_MUL_MAT)return false;
    struct ggml_tensor *x=d->src[1];
    if(x->type!=GGML_TYPE_F32 || ggml_nelements(x)!=x->ne[0] || !ggml_is_contiguous(x))return false;
    int k=x->ne[0], n=d->ne[0], other=n;
    if(k!=1536 && k!=2304 && k!=2560)return false;
    const char *a=".ffn_gate.weight", *b=".ffn_up.weight";
    if(k==2304){
        if(n!=3072)return false;
        a=".attn_q.weight"; b=".attn_gate.weight";
    }else if(k==2560 && (n==8192 || n==4096)){
        a=".attn_qkv.weight"; b=".attn_gate.weight";
        other=12288-n;
    }else if((k==1536 && n!=8960) || (k==2560 && n!=9216 && n!=10240))return false;
    if(!candidate(d,x,n,a)){
        if(!candidate(d,x,n,b))return false;
        b=a;
    }
    for(int j=i+1;j<g->n_nodes && j<=i+128;j++){
        struct ggml_tensor *next=g->nodes[j];
        if(!candidate(next,x,other,b))continue;
        if(!p->ith)joined=shared_run(d->src[0],next->src[0],x->data,d->data,future);
        ggml_barrier(p->threadpool);
        if(!joined)return false;
        *pending=next;
        ggml_compute_forward_mul_mat_scale(p,d);
        return true;
    }
    return false;
}
