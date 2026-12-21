#include "dit-matmul.h"

#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_MATMUL_INT8)
#include <arm_neon.h>

#include <cstdio>
#include <cstring>

#include "dit-matmul-split.h"
#include "ggml-cpu.h"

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

void mul9(ggml_tensor* dst, int ith, int nth, void* data) {
    const auto* w = static_cast<const ggml_tensor*>(data);
    const auto* a = static_cast<const Activation*>(dst->src[0]->data);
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
                const auto last = vld1_s8(a[b].q[j] + 64);
                const auto dup = vcombine_s8(last, last);
                tail[0] = vdotq_s32(tail[0], lo, dup);
                tail[1] = vdotq_s32(tail[1], hi, dup);
            }
            const auto scale = vcvt_f32_f16(vreinterpret_f16_s8(vld1_s8(p)));
#pragma GCC unroll 4
            for (int t = 0; t < 4; t++) {
                const auto l = dot[t][0], h = dot[t][1];
                const auto even = vcombine_s32(vget_low_s32(l), vget_low_s32(h));
                const auto odd = vcombine_s32(vget_high_s32(l), vget_high_s32(h));
                sum[2 * t] = vfmaq_f32(sum[2 * t], vcvtq_f32_s32(even), vmulq_n_f32(scale, a[b].d[2 * t]));
                sum[2 * t + 1] = vfmaq_f32(sum[2 * t + 1], vcvtq_f32_s32(odd), vmulq_n_f32(scale, a[b].d[2 * t + 1]));
            }
            sum[8] = vfmaq_f32(sum[8], vcvtq_f32_s32(vpaddq_s32(tail[0], tail[1])), vmulq_n_f32(scale, a[b].d[8]));
        }
        for (int t = 0; t < 9; t++) vst1q_f32(out + t * m + group * 4, sum[t]);
    }
    dit_row_split_release(lease);
}
}  // namespace

ggml_tensor* dit9_q8_graph(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x) {
    [[maybe_unused]] static const int logged = std::fprintf(stderr, "[LocDiT] I8MM=1 Q8_0x9 -> F32 (split K/32,M/4)\n");
    const int nb = w->ne[0] / 32;
    dit_row_split_register(nb, w->ne[1] / 4);
    auto* packed =
        ggml_custom_4d(ctx, GGML_TYPE_I8, sizeof(Activation), nb, 1, 1, &x, 1, pack9, GGML_N_TASKS_MAX, nullptr);
    ggml_set_name(packed, "dit_pack_q8x9");
    // REPACK 后端只接受 MUL_MAT。模型持有不可变影子直至静态图释放，作为
    // userdata 传入，避免调度器把它当作普通 Q8_0 张量复制。
    auto* y = ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], 9, 1, 1, &packed, 1, mul9, GGML_N_TASKS_MAX, w);
    ggml_set_name(y, "dit_i8mm_q8x9");
    return y;
}
}  // namespace voxcpm
#endif
