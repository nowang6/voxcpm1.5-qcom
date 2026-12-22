#include "vae-repack.h"

#include <cstdio>
#include <cstring>
#include <type_traits>

#include "ggml-cpu.h"
#include "voxcpm/seq-qc.h"
namespace voxcpm {
void vae_pack_lane(void* out, const void* src, int k, int m) {
    GGML_ASSERT(vae_q8_valid_width(k) && m % 4 == 0);
    auto* dst = static_cast<uint8_t*>(out);
    const int nb = k / 32;
    for (int g = 0; g < m; g += 4)
        for (int b = 0; b < nb; ++b, dst += 136)
            for (int r = 0; r < 4; ++r) {
                const auto* block = static_cast<const uint8_t*>(src) + ((g + r) * nb + b) * 34;
                vae_store_lane_block(dst, r, block);
            }
}
}  // namespace voxcpm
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
// ggml 单行用 vmlaq_n_f32。GCC 11 的该内建函数固定发出 FMUL、FADD，
// 同版本 vmlaq_f32 却可收缩为 FMLA。仅在此处隔开舍入，双行仍用 vmlaq_f32。
inline float32x4_t single_mla(float32x4_t acc, float32x4_t dot, float32x4_t scale) {
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 11
    auto product = vmulq_f32(dot, scale);
    __asm__("" : "+w"(product));
    return vaddq_f32(acc, product);
#else
    return vmlaq_f32(acc, dot, scale);
#endif
}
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
                        acc = single_mla(acc, vcvtq_f32_s32(dot), vmulq_n_f32(scale[r], xd));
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
// 非流式解码可能出现单双行混合分块，双行部分按每块一次乘加归约，
// 对应 ggml 的 nrc=2 分支，同样沿用 vmlaq_f32。
void paired(const int8_t* w, const Block* a, float* y, int, int nb) {
    float32x4_t sum = {};
    for (int b = 0; b < nb; ++b, w += 136) {
        int32x4_t lo = {}, hi = {};
        for (int j = 0; j < 4; ++j) {
            auto q = vld1_s8(a[b].q + 8 * j);
            lo = vdotq_s32(lo, vld1q_s8(w + 8 + j * 32), vcombine_s8(q, q));
            hi = vdotq_s32(hi, vld1q_s8(w + 24 + j * 32), vcombine_s8(q, q));
        }
        auto scale = vcvt_f32_f16(vreinterpret_f16_s8(vld1_s8(w)));
        sum = vmlaq_f32(sum, vcvtq_f32_s32(vpaddq_s32(lo, hi)),
                        vmulq_n_f32(scale, vreinterpret_f16_u16(vdup_n_u16(a[b].d))[0]));
    }
    vst1q_f32(y, sum);
}
// 每块四行，先放四个原始尺度，再按 4 字节交错。每条 SDOT 的四个
// lane 对应四行，同一激活字可广播给四行，无需复制激活或展开尺度。
template <int N, bool Paired = false>
void lane_rows(const int8_t* w, const Block* a, float* y, int m, int nb) {
    float32x4_t sums[2][N][4] = {};
    float32x4_t paired_sum = {};
    for (int b = 0; b < nb; b += 2) {
#pragma GCC unroll 2
        for (int j = 0; j < 2; ++j, w += 136) {
            auto d = vcvt_f32_f16(vreinterpret_f16_s8(vld1_s8(w)));
#pragma GCC unroll 2
            for (int c = 0; c < N; ++c) {
                const auto& x = a[c * nb + b + j];
                auto scale = vmulq_n_f32(d, vreinterpret_f16_u16(vdup_n_u16(x.d))[0]);
                auto l = vld1q_s8(x.q), h = vld1q_s8(x.q + 16);
                auto lane = [&](auto index) {
                    constexpr int t = decltype(index)::value;
                    auto v = vdotq_laneq_s32(vdupq_n_s32(0), vld1q_s8(w + 8 + t * 16), l, t);
                    return vdotq_laneq_s32(v, vld1q_s8(w + 72 + t * 16), h, t);
                };
                auto v0 = lane(std::integral_constant<int, 0>{});
                auto v1 = lane(std::integral_constant<int, 1>{});
                auto v2 = lane(std::integral_constant<int, 2>{});
                auto v3 = lane(std::integral_constant<int, 3>{});
                if constexpr (Paired) {
                    auto total = vaddq_s32(vaddq_s32(v0, v1), vaddq_s32(v2, v3));
                    paired_sum = vmlaq_f32(paired_sum, vcvtq_f32_s32(total), scale);
                } else {
                    auto* s = sums[j][c];
                    s[0] = single_mla(s[0], vcvtq_f32_s32(v0), scale);
                    s[1] = single_mla(s[1], vcvtq_f32_s32(v1), scale);
                    s[2] = single_mla(s[2], vcvtq_f32_s32(v2), scale);
                    s[3] = single_mla(s[3], vcvtq_f32_s32(v3), scale);
                }
            }
        }
    }
    if constexpr (Paired) {
        static_assert(N == 1);
        vst1q_f32(y, paired_sum);
    } else {
        for (int c = 0; c < N; ++c) {
            float32x4_t pair[2];
            for (int j = 0; j < 2; ++j) {
                auto* v = sums[j][c];
                pair[j] = vaddq_f32(vaddq_f32(v[0], v[1]), vaddq_f32(v[2], v[3]));
            }
            vst1q_f32(y + c * m, vaddq_f32(pair[0], pair[1]));
        }
    }
}
template <bool Lane>
void dot(ggml_tensor* dst, int ith, int nth, void* data) {
    auto* w = static_cast<ggml_tensor*>(data);
    int nb = dst->src[0]->ne[0] / 34, m = dst->ne[0], n = dst->ne[1];
    const SeqChunks chunks(m, n, nth);
    constexpr auto single = Lane ? lane_rows<1> : rows<1>;
    constexpr auto dual = Lane ? lane_rows<1, true> : paired;
    constexpr auto two_columns = Lane ? lane_rows<2> : rows<2>;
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
                (first ? dual : single)(p, a + t * nb, out, m, nb);
                // 4 行可能跨过奇数高度分块和最后一个偶数高度分块的边界。
                if (first != chunks.paired(g * 4 + 3, col + t)) {
                    float other[4];
                    (first ? single : dual)(p, a + t * nb, other, m, nb);
                    for (int r = 1; r < 4; ++r)
                        if (first != chunks.paired(g * 4 + r, col + t)) out[r] = other[r];
                }
            }
        } else if (n - col >= 2)
            two_columns(p, a, y, m, nb);
        else
            single(p, a, y, m, nb);
    }
}
}  // namespace
ggml_tensor* vae_q8_matmul(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, int threads) {
    const bool lane = w->type == GGML_TYPE_I8;
    const int64_t k = x->ne[0], m = lane ? w->ne[1] * 4 : w->ne[1];
    if (lane) {
        GGML_ASSERT(vae_q8_valid_width(k) && w->ne[0] == k / 32 * 136);
    } else {
        if (!w->buffer || std::strcmp(ggml_backend_buffer_name(w->buffer), "CPU_REPACK"))
            return ggml_mul_mat(ctx, w, x);
        GGML_ASSERT(w->type == GGML_TYPE_Q8_0 && w->ne[0] == k && vae_q8_valid_width(k));
        if (seq_all_paired(m, x->ne[1], threads)) return ggml_mul_mat(ctx, w, x);
    }
    std::fprintf(stderr, "[VAE] vae_q8_sdot K=%lld M=%lld N=%lld lane=%d\n", (long long)k, (long long)m,
                 (long long)x->ne[1], lane);
    auto* packed =
        ggml_custom_4d(ctx, GGML_TYPE_I8, k / 32 * 34, x->ne[1], 1, 1, &x, 1, pack, GGML_N_TASKS_MAX, nullptr);
    return ggml_set_name(ggml_custom_4d(ctx, GGML_TYPE_F32, m, x->ne[1], 1, 1, &packed, 1,
                                        lane ? dot<true> : dot<false>, GGML_N_TASKS_MAX, w),
                         lane ? "vae_q8_lane" : "vae_q8_sdot");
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
