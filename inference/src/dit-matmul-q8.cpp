#include "dit-matmul.h"

#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_MATMUL_INT8)
#include <arm_neon.h>

#include <cstdio>
#include <cstring>
#include <type_traits>

#include "dit-matmul-split.h"
#include "ggml-cpu.h"
#include "ggml-cpu/vec.h"
#include "p0-options.h"

namespace voxcpm {
namespace {
// ggml 0.22 CPU_REPACK q8_0_4x8 每块 4 个半精度尺度，随后 4 组 4×8 字节。
// 激活按 K 块连续存放，最后一列直接存 8 字节，供 SDOT 广播。
struct Activation {
    float d[9];
    int8_t q[4][9 * 8];
};
static_assert(sizeof(Activation) == 324);
constexpr int weight_bytes = 4 * (2 + 32);
void pack9(ggml_tensor* dst, int ith, int nth, void*) {
    const auto* x = static_cast<const float*>(dst->src[0]->data);
    auto* out = static_cast<Activation*>(dst->data);
    const int k = dst->src[0]->ne[0];
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    for (int b = ith; b < k / 32; b += nth) {
        for (int t = 0; t < 9; t++) {
            // ARM 的单行和四行实现均用最近偶数舍入，尺度先舍入到 F16。
            alignas(16) int8_t block[34];
            quantize(x + t * k + b * 32, block, 32);
            ggml_fp16_t d;
            std::memcpy(&d, block, 2);
            out[b].d[t] = ggml_fp16_to_fp32(d);
            for (int j = 0; j < 4; j++) std::memcpy(out[b].q[j] + t * 8, block + 2 + j * 8, 8);
        }
    }
}

// I8MM 每次计算两列、两行。尺度预展开为 [a,a,b,b]，最后一列补零。
// 交错格式只存在于激活 arena，不修改 4x8 REPACK 权重。
struct PairActivation {
    float d[5][4];
    int8_t q[4][80];
};
static_assert(sizeof(PairActivation) == 400);

template <bool Swiglu>
void pack_pairs(ggml_tensor* dst, int ith, int nth, void*) {
    auto* out = static_cast<PairActivation*>(dst->data);
    auto* x = static_cast<const float*>(dst->src[0]->data);
    const int k = dst->src[0]->ne[0], nb = k / 32;
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    // 连续处理四个块，SwiGLU 结果仅暂存在线程栈上。两种 K 都是 128 的倍数。
    constexpr int batch = 4;
    for (int i = nb / batch * ith / nth; i < nb / batch * (ith + 1) / nth; ++i) {
        for (int c = 0; c < 9; ++c) {
            const int offset = c * k + i * batch * 32;
            const float* src = x + offset;
            alignas(16) float h[batch * 32];
            if constexpr (Swiglu) {
                auto* up = static_cast<const float*>(dst->src[1]->data);
                ggml_vec_swiglu_f32(batch * 32, h, src, up + offset);
                src = h;
            }
            alignas(16) int8_t blocks[batch * 34];
            quantize(src, blocks, batch * 32);
            for (int b = 0; b < batch; ++b) {
                auto& a = out[i * batch + b];
                const auto* block = blocks + b * 34;
                ggml_fp16_t d;
                std::memcpy(&d, block, 2);
                const float scale = ggml_fp16_to_fp32(d);
                vst1_f32(a.d[c / 2] + 2 * (c % 2), vdup_n_f32(scale));
                for (int j = 0; j < 4; ++j) std::memcpy(a.q[j] + c * 8, block + 2 + j * 8, 8);
            }
        }
        for (int b = 0; b < batch; b++) {
            auto& a = out[i * batch + b];
            a.d[4][2] = a.d[4][3] = 0;
            for (auto& q : a.q) std::memset(q + 72, 0, 8);
        }
    }
}
template <bool Pairs>
void mul9(ggml_tensor* dst, int ith, int nth, void* data) {
    const auto* w = static_cast<const ggml_tensor*>(data);
    const auto* a = static_cast<const std::conditional_t<Pairs, PairActivation, Activation>*>(dst->src[0]->data);
    auto* out = static_cast<float*>(dst->data);
    const int nb = w->ne[0] / 32, m = w->ne[1];
    // 以 K 块数和四行组数为键，与浮点路径分别校准。
    const auto lease = dit_row_split_acquire(nb, m / 4, ith, nth);
    for (int group = lease.begin; group < lease.end; group++) {
        const auto* p = static_cast<const int8_t*>(w->data) + group * nb * weight_bytes;
        float32x4_t sum[9] = {};
        for (int b = 0; b < nb; b++, p += weight_bytes) {
            int32x4_t dot[4][2] = {}, tail[2] = {};
#pragma GCC unroll 4
            for (int j = 0; j < 4; j++) {
                const auto lo = vld1q_s8(p + 8 + j * 32);
                const auto hi = vld1q_s8(p + 24 + j * 32);
#pragma GCC unroll 4
                for (int t = 0; t < 4; t++) {
                    const auto x = vld1q_s8(a[b].q[j] + t * 16);
                    dot[t][0] = vmmlaq_s32(dot[t][0], x, lo);
                    dot[t][1] = vmmlaq_s32(dot[t][1], x, hi);
                }
                if constexpr (Pairs) {
                    auto l = vld1q_s8(a[b].q[j] + 64);
                    tail[0] = vmmlaq_s32(tail[0], l, lo);
                    tail[1] = vmmlaq_s32(tail[1], l, hi);
                } else {
                    const auto last = vld1_s8(a[b].q[j] + 64);
                    const auto dup = vcombine_s8(last, last);
                    tail[0] = vdotq_s32(tail[0], lo, dup);
                    tail[1] = vdotq_s32(tail[1], hi, dup);
                }
            }
            const auto scale = vcvt_f32_f16(vreinterpret_f16_s8(vld1_s8(p)));
            if constexpr (Pairs) {
                // 不在块内拆解 SMMLA 的输出。每条通道仍按原块顺序做一次 FMA。
                const auto s0 = vcombine_f32(vget_low_f32(scale), vget_low_f32(scale));
                const auto s1 = vcombine_f32(vget_high_f32(scale), vget_high_f32(scale));
#pragma GCC unroll 4
                for (int i = 0; i < 4; i++) {
                    const auto s = vld1q_f32(a[b].d[i]);
                    sum[i * 2] = vfmaq_f32(sum[i * 2], vcvtq_f32_s32(dot[i][0]), vmulq_f32(s, s0));
                    sum[i * 2 + 1] = vfmaq_f32(sum[i * 2 + 1], vcvtq_f32_s32(dot[i][1]), vmulq_f32(s, s1));
                }
                const auto last = vcombine_s32(vget_low_s32(tail[0]), vget_low_s32(tail[1]));
                sum[8] = vfmaq_f32(sum[8], vcvtq_f32_s32(last), vmulq_n_f32(scale, a[b].d[4][0]));
            } else {
#pragma GCC unroll 4
                for (int t = 0; t < 4; t++) {
                    const auto l = dot[t][0], h = dot[t][1];
                    const auto even = vcombine_s32(vget_low_s32(l), vget_low_s32(h));
                    const auto odd = vcombine_s32(vget_high_s32(l), vget_high_s32(h));
                    sum[2 * t] = vfmaq_f32(sum[2 * t], vcvtq_f32_s32(even), vmulq_n_f32(scale, a[b].d[2 * t]));
                    sum[2 * t + 1] =
                        vfmaq_f32(sum[2 * t + 1], vcvtq_f32_s32(odd), vmulq_n_f32(scale, a[b].d[2 * t + 1]));
                }
                sum[8] = vfmaq_f32(sum[8], vcvtq_f32_s32(vpaddq_s32(tail[0], tail[1])), vmulq_n_f32(scale, a[b].d[8]));
            }
        }
        if constexpr (Pairs) {
            for (int t = 0; t < 8; t += 2) {
                auto lo = sum[t], hi = sum[t + 1];
                sum[t] = vcombine_f32(vget_low_f32(lo), vget_low_f32(hi));
                sum[t + 1] = vcombine_f32(vget_high_f32(lo), vget_high_f32(hi));
            }
        }
        for (int t = 0; t < 9; t++) vst1q_f32(out + t * m + group * 4, sum[t]);
    }
    dit_row_split_release(lease);
}
}  // namespace
ggml_tensor* dit9_q8_mlp(ggml_context* ctx, ggml_tensor* gate, ggml_tensor* up, ggml_tensor* down, ggml_tensor* x,
                         bool student9, bool protected_q8) {
    if (!student9 || !protected_q8 || !p0_enabled("VOXCPM_DIT_Q8_FUSE9") || x->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(x) || !ggml_is_contiguous(x) || x->ne[0] != 1024 || x->ne[1] != 9 ||
        dit9_kernel(gate, true) != Dit9Kernel::kQ8 || dit9_kernel(up, true) != Dit9Kernel::kQ8 ||
        dit9_kernel(down, true) != Dit9Kernel::kQ8 || gate->ne[0] != 1024 || up->ne[0] != 1024 || down->ne[0] != 4096)
        return nullptr;
    [[maybe_unused]] static const int logged =
        std::fprintf(stderr, "[LocDiT] I8MM=1 Q8_0x9 fuse9=on shared=gate,up swiglu_pack=on\n");
    auto project = [&](ggml_tensor* w, ggml_tensor* packed) {
        dit_row_split_register(w->ne[0] / 32, w->ne[1] / 4);
        return ggml_set_name(
            ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], 9, 1, 1, &packed, 1, mul9<true>, GGML_N_TASKS_MAX, w),
            "dit_i8mm_pairs9");
    };
    auto* shared = ggml_set_name(ggml_custom_4d(ctx, GGML_TYPE_I8, sizeof(PairActivation), 1024 / 32, 1, 1, &x, 1,
                                                pack_pairs<false>, GGML_N_TASKS_MAX, nullptr),
                                 "dit_pack_pairs9");
    ggml_tensor* args[] = {project(gate, shared), project(up, shared)};
    auto* h = ggml_set_name(ggml_custom_4d(ctx, GGML_TYPE_I8, sizeof(PairActivation), 4096 / 32, 1, 1, args, 2,
                                           pack_pairs<true>, GGML_N_TASKS_MAX, nullptr),
                            "dit_swiglu_pack9");
    return project(down, h);
}

ggml_tensor* dit9_q8_graph(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x) {
    [[maybe_unused]] static const int logged = std::fprintf(stderr, "[LocDiT] I8MM=1 Q8_0x9 -> F32 (split K/32,M/4)\n");
    const int nb = w->ne[0] / 32;
    dit_row_split_register(nb, w->ne[1] / 4);
    auto* packed =
        ggml_custom_4d(ctx, GGML_TYPE_I8, sizeof(Activation), nb, 1, 1, &x, 1, pack9, GGML_N_TASKS_MAX, nullptr);
    ggml_set_name(packed, "dit_pack_q8x9");
    // REPACK 后端只接受 MUL_MAT。模型持有不可变影子直至静态图释放，作为
    // userdata 传入，避免调度器把它当作普通 Q8_0 张量复制。
    auto* y = ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], 9, 1, 1, &packed, 1, mul9<false>, GGML_N_TASKS_MAX, w);
    ggml_set_name(y, "dit_i8mm_q8x9");
    return y;
}
}  // namespace voxcpm
#else
namespace voxcpm {
ggml_tensor* dit9_q8_mlp(ggml_context*, ggml_tensor*, ggml_tensor*, ggml_tensor*, ggml_tensor*, bool, bool) {
    return nullptr;
}
}  // namespace voxcpm
#endif
