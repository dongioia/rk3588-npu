// SPDX-License-Identifier: AGPL-3.0-only
// Inside ggml_compute_forward_mul_mat, after Q8_0 conversion and its barrier.
    if (tb_enabled >= 3 && tb_submit && !tb_failed && nth == 4 &&
        src0->type == GGML_TYPE_Q2_0 && src1->type == GGML_TYPE_F32 &&
        vec_dot_type == GGML_TYPE_Q8_0 && ne00 == ne10 &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        ne0 == ne01 && ne1 == ne11 && params->wdata &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && dst->type == GGML_TYPE_F32) {
        const int group = tb_group(src0->name, ne00, ne01, ne11);
        if (group >= 0) {
            const int cols = ne01/2;
            const int tile = ne11==1 ? 1 : 4;
            const char *q = params->wdata;
            float *out = dst->data;
            const size_t stride = (ne00/32)*sizeof(block_q8_0);
            const block_q2_0 *w = tb_panels(src0);
            const bool sent = !ith && tb_submit(group, ne11, src0->data, q, NULL);
            for (int ch=cols+ith*cols/nth; ch<cols+(ith+1)*cols/nth; ++ch)
                for (int i=0; i<ne11; i+=tile)
                    tb_fast(ne00,tile,out+i*ne01+ch,ne01,w+ch*(ne00/64),q+i*stride,stride);
            if (!ith) tb_recover = !sent || !tb_submit(group,ne11,src0->data,q,out);
            ggml_barrier(params->threadpool);
            if (tb_recover) {
                // All workers replace the entire missing prefix before scaling.
                for (int ch=ith*cols/nth; ch<(ith+1)*cols/nth; ++ch)
                    for (int i=0; i<ne11; i+=tile)
                        tb_fast(ne00,tile,out+i*ne01+ch,ne01,w+ch*(ne00/64),q+i*stride,stride);
                if (!ith) tb_failed = 1;
                ggml_barrier(params->threadpool);
            }
            if (!tb_recover && (tb_enabled==6 || tb_enabled==8 || tb_enabled==10)) {
                for (int ch=ith; ch<cols; ch+=nth) {
                    float ref;
                    tb_fast(ne00,1,&ref,1,w+ch*(ne00/64),q,stride);
                    GGML_ASSERT(!memcmp(&ref,out+ch,sizeof(ref)));
                }
                ggml_barrier(params->threadpool);
            }
            ggml_compute_forward_mul_mat_scale(params,dst);
            return;
        }
    }
