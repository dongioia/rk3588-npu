// SPDX-License-Identifier: AGPL-3.0-only
// Inserted in ggml_cpu_try_fuse_ops after the reference and fusion checks.
    if ((tb_enabled>=7 && tb_enabled<=10) && !tb_failed && tb_submit &&
        !cplan->abort_callback && params->nth==4 && node_n+1<cgraph->n_nodes &&
        node->op==GGML_OP_MUL_MAT && params->wdata &&
        params->wsize>=128*sizeof(block_q8_0)) {
        struct ggml_tensor *dst[2]={node,cgraph->nodes[node_n+1]};
        const struct ggml_tensor *x=node->src[1];
        if (dst[1]->op!=GGML_OP_MUL_MAT || dst[1]->src[1]!=x ||
            x->type!=GGML_TYPE_F32 || x->ne[0]!=4096 || ggml_nelements(x)!=4096 ||
            !ggml_is_contiguous(x) || type_traits_cpu[GGML_TYPE_Q2_0].vec_dot_type!=GGML_TYPE_Q8_0)
            return 0;
        struct tb_pair pair;
        for (int j=0;j<2;j++) {
            const struct ggml_tensor *a=dst[j]->src[0];
            if (!(dst[j]->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                dst[j]->type!=GGML_TYPE_F32 || dst[j]->ne[0]!=12288 ||
                ggml_nelements(dst[j])!=12288 || !ggml_is_contiguous(dst[j]) ||
                a->type!=GGML_TYPE_Q2_0 || a->ne[0]!=4096 || a->ne[1]!=12288 ||
                a->ne[2]!=1 || a->ne[3]!=1 || !ggml_is_contiguous(a) ||
                !strstr(a->name,j?".ffn_up.weight":".ffn_gate.weight")) return 0;
            pair.weight[j]=a->data;
            pair.output[j]=dst[j]->data;
        }
        // Both outputs must survive into the following GLU.
        if (node_n+2>=cgraph->n_nodes || cgraph->nodes[node_n+2]->op!=GGML_OP_GLU ||
            cgraph->nodes[node_n+2]->src[0]!=dst[0] || cgraph->nodes[node_n+2]->src[1]!=dst[1])
            return 0;
        const int ith=params->ith;
        block_q8_0 *q=params->wdata;
        type_traits_cpu[GGML_TYPE_Q8_0].from_float((const float*)x->data+1024*ith,q+32*ith,1024);
        ggml_barrier(params->threadpool);
        const bool sent=!ith && tb_submit(5,1,&pair,q,NULL);
        const block_q2_0 *bank[2];
        for (int j=0;j<2;j++) {
            bank[j]=tb_panels(dst[j]->src[0]);
            for (int ch=6144+1536*ith;ch<6144+1536*(ith+1);ch++)
                tb_fast(4096,1,pair.output[j]+ch,12288,bank[j]+64*ch,(const char*)q,0);
        }
        if (!ith) tb_recover=!sent || !tb_submit(5,1,&pair,q,pair.output[0]);
        ggml_barrier(params->threadpool);
        if (tb_recover || tb_enabled==8 || tb_enabled==10) {
            for (int j=0;j<2;j++) for (int ch=1536*ith;ch<1536*(ith+1);ch++) {
                float ref;
                tb_fast(4096,1,&ref,1,bank[j]+64*ch,(const char*)q,0);
                if (tb_recover) pair.output[j][ch]=ref;
                else GGML_ASSERT(!memcmp(&ref,pair.output[j]+ch,sizeof(ref)));
            }
            if (!ith && tb_recover) tb_failed=1;
            ggml_barrier(params->threadpool);
        }
        for (int j=0;j<2;j++) ggml_compute_forward_mul_mat_scale(params,dst[j]);
        return 1;
    }
