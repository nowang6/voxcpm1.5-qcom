// DiT layers 2/3 Q/O: reuse F16 loads while retaining each dot product's accumulation and reduction order.
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_FEATURE_SVE) && GGML_VEC_DOT_UNROLL == 2

static inline void voxcpm_f16_2x2(int n, const ggml_fp16_t * w0, const ggml_fp16_t * w1,
                                 const ggml_fp16_t * x0, const ggml_fp16_t * x1, float * out) {
    GGML_F16_VEC s00[GGML_F16_ARR] = { GGML_F16_VEC_ZERO };
    GGML_F16_VEC s10[GGML_F16_ARR] = { GGML_F16_VEC_ZERO };
    GGML_F16_VEC s01[GGML_F16_ARR] = { GGML_F16_VEC_ZERO };
    GGML_F16_VEC s11[GGML_F16_ARR] = { GGML_F16_VEC_ZERO };
    for (int i = 0; i < n; i += GGML_F16_STEP) {
        for (int j = 0; j < GGML_F16_ARR; ++j) {
            const GGML_F16_VEC a0 = GGML_F16_VEC_LOAD(w0 + i + j * GGML_F16_EPR, j);
            const GGML_F16_VEC a1 = GGML_F16_VEC_LOAD(w1 + i + j * GGML_F16_EPR, j);
            const GGML_F16_VEC b0 = GGML_F16_VEC_LOAD(x0 + i + j * GGML_F16_EPR, j);
            const GGML_F16_VEC b1 = GGML_F16_VEC_LOAD(x1 + i + j * GGML_F16_EPR, j);
            s00[j] = GGML_F16_VEC_FMA(s00[j], a0, b0);
            s10[j] = GGML_F16_VEC_FMA(s10[j], a1, b0);
            s01[j] = GGML_F16_VEC_FMA(s01[j], a0, b1);
            s11[j] = GGML_F16_VEC_FMA(s11[j], a1, b1);
        }
    }
    ggml_float a, b, c, d;
    GGML_F16_VEC_REDUCE(a, s00); GGML_F16_VEC_REDUCE(b, s10);
    GGML_F16_VEC_REDUCE(c, s01); GGML_F16_VEC_REDUCE(d, s11);
    out[0] = (float) a; out[1] = (float) b; out[2] = (float) c; out[3] = (float) d;
}

static inline float * voxcpm_f16_dst(struct ggml_tensor * dst, int64_t col) {
    const int64_t i1 = col % dst->ne[1];
    const int64_t i2 = col / dst->ne[1] % dst->ne[2];
    const int64_t i3 = col / (dst->ne[1] * dst->ne[2]);
    return (float *) ((char *) dst->data + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
}

static bool voxcpm_f16_qo_chunk(const struct ggml_compute_params * params, struct ggml_tensor * dst,
                               int64_t r0, int64_t r1, int64_t c0, int64_t c1) {
    const struct ggml_tensor * w = dst->src[0];
    const struct ggml_tensor * x = dst->src[1];
    if (params->use_ref || w->type != GGML_TYPE_F16 || w->ne[0] % GGML_F16_STEP != 0 ||
        w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) ||
        (x->type != GGML_TYPE_F32 && !(x->type == GGML_TYPE_F16 && ggml_is_contiguous(x)))) return false;
    const char * name = ggml_get_name(w);
    if (strcmp(name, "dit.decoder.layers.2.self_attn.q_proj.weight") != 0 &&
        strcmp(name, "dit.decoder.layers.2.self_attn.o_proj.weight") != 0 &&
        strcmp(name, "dit.decoder.layers.3.self_attn.q_proj.weight") != 0 &&
        strcmp(name, "dit.decoder.layers.3.self_attn.o_proj.weight") != 0) return false;
    const int n = (int) w->ne[0];
    ggml_fp16_t * activations = (ggml_fp16_t *) (x->type == GGML_TYPE_F16 ? x->data : params->wdata);
    for (int64_t cb = c0; cb < c1; cb += 16) {
        const int64_t ce = MIN(cb + 16, c1);
        for (int64_t rb = r0; rb < r1; rb += 16) {
            const int64_t re = MIN(rb + 16, r1);
            int64_t col = cb;
            for (; col + 1 < ce; col += 2) {
                float * d0 = voxcpm_f16_dst(dst, col);
                float * d1 = voxcpm_f16_dst(dst, col + 1);
                int64_t row = rb;
                for (; row + 1 < re; row += 2) {
                    float out[4];
                    voxcpm_f16_2x2(n, (ggml_fp16_t *) ((char *) w->data + row * w->nb[1]),
                        (ggml_fp16_t *) ((char *) w->data + (row + 1) * w->nb[1]),
                        activations + col * n, activations + (col + 1) * n, out);
                    d0[row] = out[0]; d0[row+1] = out[1]; d1[row] = out[2]; d1[row+1] = out[3];
                }
                for (; row < re; ++row) {
                    ggml_vec_dot_f16(n, d0 + row, 0, (ggml_fp16_t *) ((char *) w->data + row * w->nb[1]), 0, activations + col * n, 0, 1);
                    ggml_vec_dot_f16(n, d1 + row, 0, (ggml_fp16_t *) ((char *) w->data + row * w->nb[1]), 0, activations + (col+1) * n, 0, 1);
                }
            }
            for (; col < ce; ++col) {
                float * d = voxcpm_f16_dst(dst, col); int64_t row = rb;
                for (; row + 1 < re; row += 2) {
                    float out[2];
                    ggml_vec_dot_f16_unroll(n, (int) w->nb[1], out, (char *) w->data + row * w->nb[1], activations + col * n);
                    d[row] = out[0]; d[row+1] = out[1];
                }
                for (; row < re; ++row)
                    ggml_vec_dot_f16(n, d + row, 0, (ggml_fp16_t *) ((char *) w->data + row * w->nb[1]), 0, activations + col * n, 0, 1);
            }
        }
    }
    return true;
}
#endif
