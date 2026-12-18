// SPDX-License-Identifier: AGPL-3.0-only
// Shared Inkling GGML weight and activation decoding. See NOTICE.
float nvscale(uint8_t v) {
    require(v < 127, "invalid UE4M3");
    int e = v >> 3, m = v & 7;
    return std::ldexp(float(e ? 8 + m : m), e ? e - 11 : -10);
}

struct Tiles {
    bool down;
    int m, k;
    std::vector<int8_t> w, a;
    Vec block, sub, act;
    Tiles(bool d, int count) : down(d), m(count), k(d ? 1152 : H),
        w(groups*H*width), a(groups*m*width), block(H*9), sub(H*groups), act(m*groups) {}

    void weights(const void *src, int r) {
        for (int g = 0; g < groups; ++g) {
            auto out = &w[(g*H+r)*width];
            if (down) {
                const auto &b = static_cast<const block_nvfp4 *>(src)[g/4];
                sub[r*groups+g] = nvscale(b.d[g%4]);
                for (int j=0; j<8; ++j) {
                    int q=b.qs[(g%4)*8+j];
                    out[j]=kvalues_mxfp4[q&15];
                    out[j+8]=kvalues_mxfp4[q>>4];
                }
            } else {
                const auto &b = static_cast<const block_iq3_xxs *>(src)[g/8];
                block[r*9+g/8] = ggml_fp16_to_fp32(b.d);
                uint32_t meta;
                memcpy(&meta,b.qs+64+4*(g%8),4);
                sub[r*groups+g] = 0.5f + float(meta>>28);
                for (int j=0; j<8; ++j) {
                    auto grid = iq3xxs_grid[b.qs[(g%8)*8+j]];
                    auto signs = ksigns_iq2xs[(meta>>(7*(j/2)))&127];
                    for (int l=0;l<4;++l) {
                        int v=(grid>>(8*l))&255;
                        out[4*j+l] = (signs & (1<<((j%2)*4+l))) ? -v : v;
                    }
                }
            }
        }
    }

    void activation(const float *src, int i) {
        auto type = down ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
        auto quant = ggml_get_type_traits_cpu(type)->from_float;
        require(quant != nullptr, "activation encoder");
        block_q8_0 q0[36];
        block_q8_K qk[9];
        quant(src,down ? static_cast<void*>(q0) : static_cast<void*>(qk),k);
        for (int g=0;g<groups;++g) {
            auto dst=&a[(g*m+i)*width];
            if (down) {
                memcpy(dst,q0[g/2].qs+16*(g%2),16);
                act[i*groups+g]=ggml_fp16_to_fp32(q0[g/2].d);
            } else {
                memcpy(dst,qk[g/8].qs+32*(g%8),32);
                act[i*groups+g]=qk[g/8].d;
            }
        }
    }
    float reduce(int i,int r,const int32_t *dots) const {
        const auto *sc=&sub[r*groups];
        const auto *dy=&act[i*groups];
        if (down) {
            float32x4_t acc=vdupq_n_f32(0);
            for (int g=0;g<groups;g+=4) {
                auto p=vcvtq_f32_s32(vld1q_s32(dots+g));
                auto d=vmulq_f32(vld1q_f32(sc+g),vld1q_f32(dy+g));
                acc=vfmaq_f32(acc,p,d);
            }
            return vaddvq_f32(acc);
        }
        float sum=0;
        for (int g=0;g<groups;g+=8) {
            float even=0,odd=0;
            for (int j=g;j<g+8;j+=2) {
                even += dots[j]*sc[j];
                odd += dots[j+1]*sc[j+1];
            }
            sum=std::fma(block[r*9+g/8]*dy[g],even+odd,sum);
        }
        return sum*0.5f;
    }
};
