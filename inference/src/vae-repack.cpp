#include "vae-repack.h"

#include <cstdio>
#include <cstring>

#include "ggml-cpu.h"
#include "voxcpm/seq-qc.h"
#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_MATMUL_INT8)
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
namespace voxcpm {
bool p0_i8mm() {
    return ggml_cpu_has_matmul_int8() && (getauxval(AT_HWCAP2) & HWCAP2_I8MM) && (getauxval(AT_HWCAP) & HWCAP_ASIMDDP);
}
namespace {
struct Block {
    ggml_fp16_t d;
    int8_t q[32];
};
static_assert(sizeof(Block) == 34);
void pack(ggml_tensor* dst, int ith, int nth, void*) {
    auto* x = dst->src[0];
    auto quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    for (int i = ith; i < x->ne[1]; i += nth)
        quant(reinterpret_cast<const float*>(static_cast<const char*>(x->data) + x->nb[1] * i),
              static_cast<char*>(dst->data) + dst->nb[1] * i, x->ne[0]);
}
// q8_0_4x8：四个尺度，随后每组 8 字节按行交错。奇数列保持
// ggml 单行点积的四个 lane 和奇偶块两个累加器，最后分别横向求和。
template <int N>
void rows(const int8_t* w, const Block* a, float* y, int m, int nb) {
    // 每个向量并行两行、每行两条归约通道。按 8 字节复制激活，直接读交错权重。
    float32x4_t sum[N][2][2][2] = {};
    for (int base = 0; base < nb; base += 2) {
#pragma GCC unroll 2
        for (int j = 0; j < 2; ++j, w += 136) {
            const auto d = vcvt_f32_f16(vreinterpret_f16_s8(vld1_s8(w)));
            const float32x4_t scale[] = {vzip1q_f32(d, d), vzip2q_f32(d, d)};
#pragma GCC unroll 2
            for (int half = 0; half < 2; ++half) {
                auto* p = w + 8 + half * 32;
                const int8x16_t w0[] = {vld1q_s8(p), vld1q_s8(p + 16)};
                const int8x16_t w1[] = {vld1q_s8(p + 64), vld1q_s8(p + 80)};
#pragma GCC unroll 2
                for (int c = 0; c < N; ++c) {
                    const auto& x = a[c * nb + base + j];
                    auto l = vld1_s8(x.q + half * 8), h = vld1_s8(x.q + 16 + half * 8);
                    float xd = vreinterpret_f16_u16(vdup_n_u16(x.d))[0];
#pragma GCC unroll 2
                    for (int r = 0; r < 2; ++r) {
                        auto dot =
                            vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0[r], vcombine_s8(l, l)), w1[r], vcombine_s8(h, h));
                        auto& acc = sum[c][r][half][j];
                        acc = vaddq_f32(acc, vmulq_f32(vcvtq_f32_s32(dot), vmulq_n_f32(scale[r], xd)));
                    }
                }
            }
        }
    }
    for (int c = 0; c < N; ++c)
        for (int r = 0; r < 2; ++r) {
            float32x2_t pair[2];
            for (int j = 0; j < 2; ++j) {
                auto v = vpaddq_f32(sum[c][r][0][j], sum[c][r][1][j]);
                pair[j] = vadd_f32(vget_low_f32(v), vget_high_f32(v));
            }
            vst1_f32(y + c * m + r * 2, vadd_f32(pair[0], pair[1]));
        }
}
// 非流式解码可能出现单双行混合分块，双行部分按每块一次 FMA 归约。
void paired(const int8_t* w, const Block* a, float* y, int nb) {
    float32x4_t sum = {};
    for (int b = 0; b < nb; ++b, w += 136) {
        int32x4_t lo = {}, hi = {};
        for (int j = 0; j < 4; ++j) {
            auto q = vld1_s8(a[b].q + 8 * j);
            lo = vdotq_s32(lo, vld1q_s8(w + 8 + j * 32), vcombine_s8(q, q));
            hi = vdotq_s32(hi, vld1q_s8(w + 24 + j * 32), vcombine_s8(q, q));
        }
        auto scale = vcvt_f32_f16(vreinterpret_f16_s8(vld1_s8(w)));
        sum = vfmaq_f32(sum, vcvtq_f32_s32(vpaddq_s32(lo, hi)),
                        vmulq_n_f32(scale, vreinterpret_f16_u16(vdup_n_u16(a[b].d))[0]));
    }
    vst1q_f32(y, sum);
}
void dot(ggml_tensor* dst, int ith, int nth, void* data) {
    auto* w = static_cast<ggml_tensor*>(data);
    int nb = w->ne[0] / 32, m = w->ne[1], n = dst->ne[1];
    const SeqChunks chunks(m, n, nth);
    const int groups = m / 4, tasks = groups * ((n + 1) / 2);
    for (int i = tasks * ith / nth; i < tasks * (ith + 1) / nth; ++i) {
        int col = i / groups * 2, g = i % groups;
        auto* p = static_cast<const int8_t*>(w->data) + g * nb * 136;
        auto* a = static_cast<const Block*>(dst->src[0]->data) + col * nb;
        auto* y = static_cast<float*>(dst->data) + col * m + g * 4;
        if (!(n % 2)) {
            for (int t = 0; t < 2; ++t) {
                auto* out = y + t * m;
                const bool first = chunks.paired(g * 4, col + t);
                if (first)
                    paired(p, a + t * nb, out, nb);
                else
                    rows<1>(p, a + t * nb, out, m, nb);
                // 4 行可能跨过奇数高度分块和最后一个偶数高度分块的边界。
                if (first != chunks.paired(g * 4 + 3, col + t)) {
                    float other[4];
                    if (first)
                        rows<1>(p, a + t * nb, other, m, nb);
                    else
                        paired(p, a + t * nb, other, nb);
                    for (int r = 1; r < 4; ++r)
                        if (first != chunks.paired(g * 4 + r, col + t)) out[r] = other[r];
                }
            }
        } else if (n - col >= 2)
            rows<2>(p, a, y, m, nb);
        else
            rows<1>(p, a, y, m, nb);
    }
}
}  // namespace
ggml_tensor* vae_q8_matmul(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, int threads) {
    if (!w->buffer || std::strcmp(ggml_backend_buffer_name(w->buffer), "CPU_REPACK")) return ggml_mul_mat(ctx, w, x);
    GGML_ASSERT(w->type == GGML_TYPE_Q8_0 && vae_q8_valid_width(w->ne[0]));
    if (seq_all_paired(w->ne[1], x->ne[1], threads)) return ggml_mul_mat(ctx, w, x);
    std::fprintf(stderr, "[VAE] vae_q8_sdot K=%lld M=%lld N=%lld\n", (long long)w->ne[0], (long long)w->ne[1],
                 (long long)x->ne[1]);
    auto* packed =
        ggml_custom_4d(ctx, GGML_TYPE_I8, w->ne[0] / 32 * 34, x->ne[1], 1, 1, &x, 1, pack, GGML_N_TASKS_MAX, nullptr);
    return ggml_set_name(
        ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1, &packed, 1, dot, GGML_N_TASKS_MAX, w),
        "vae_q8_sdot");
}
}  // namespace voxcpm
#else
namespace voxcpm {
bool p0_i8mm() {
    return false;
}
ggml_tensor* vae_q8_matmul(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, int) {
    return ggml_mul_mat(ctx, w, x);
}
}  // namespace voxcpm
#endif
