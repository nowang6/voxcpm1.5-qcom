#include "feat-matmul.h"
#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>

#include <cstring>

#include "dit-matmul-split.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
namespace voxcpm {
namespace {
struct Block {
    ggml_fp16_t d;
    int8_t q[32];
};
struct Activations {
    float d[5];
    int8_t q[5][32];
};
static_assert(sizeof(Block) == 34 && sizeof(Activations) == 180);
void pack5(ggml_tensor* dst, int ith, int nth, void*) {
    auto* x = static_cast<const float*>(dst->src[0]->data);
    auto* a = static_cast<Activations*>(dst->data);
    const int k = dst->src[0]->ne[0];
    auto quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    for (int b = k / 32 * ith / nth; b < k / 32 * (ith + 1) / nth; ++b) {
        for (int c = 0; c < 5; ++c) {
            Block block;
            quant(x + c * k + b * 32, &block, 32);
            a[b].d[c] = ggml_fp16_to_fp32(block.d);
            std::memcpy(a[b].q[c], block.q, 32);
        }
    }
}
// 五列为奇数，ggml 对所有输出行都用 nrc=1。每块保留四条点积通道，
// 奇偶块分开累加后分别横向求和。与参考实现同用 vmlaq_n_f32。
void dot5(ggml_tensor* dst, int ith, int nth, void*) {
    const auto* w = static_cast<const Block*>(dst->src[0]->data);
    const auto* a = static_cast<const Activations*>(dst->src[1]->data);
    auto* y = static_cast<float*>(dst->data);
    const int k = dst->src[0]->ne[0], m = dst->ne[0], nb = k / 32;
    const auto rows = dit_row_split_reuse(k, m, ith, nth);
    for (int r = rows.begin; r < rows.end; ++r) {
        float32x4_t acc[2][5] = {};
        for (int b = 0; b < nb; b += 2) {
#pragma GCC unroll 2
            for (int j = 0; j < 2; ++j) {
                const auto& weight = w[r * nb + b + j];
                const auto& x = a[b + j];
                const auto lo = vld1q_s8(weight.q), hi = vld1q_s8(weight.q + 16);
                const float d = vreinterpret_f16_u16(vdup_n_u16(weight.d))[0];
#pragma GCC unroll 5
                for (int c = 0; c < 5; ++c) {
                    auto dot = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(x.q[c]));
                    dot = vdotq_s32(dot, hi, vld1q_s8(x.q[c] + 16));
                    acc[j][c] = vmlaq_n_f32(acc[j][c], vcvtq_f32_s32(dot), d * x.d[c]);
                }
            }
        }
        for (int c = 0; c < 5; ++c) y[c * m + r] = vaddvq_f32(acc[0][c]) + vaddvq_f32(acc[1][c]);
    }
}
}  // namespace
ggml_tensor* FeatMatmul::project(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x) {
    const auto k = w->ne[0], m = w->ne[1];
    const bool shape = (k == 1024 && (m == 128 || m == 1024 || m == 4096)) || (k == 4096 && m == 1024);
    // dot5 按奇偶两块配对遍历，K 须为 64 的倍数；白名单形状均满足，留作硬守卫。
    const bool paired = k % 64 == 0;
    // 激活在建图期尚未分配（buffer 为空），分配后须在主机内存；权重同样须为普通 CPU buffer。
    const bool host = w->buffer && ggml_backend_buffer_is_host(w->buffer) && !w->extra &&
                      (!x->buffer || ggml_backend_buffer_is_host(x->buffer));
    if (!enabled || !shape || !paired || w->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 || x->ne[0] != k ||
        x->ne[1] != 5 || !ggml_is_matrix(x) || !ggml_is_matrix(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(w) ||
        !host || !(getauxval(AT_HWCAP) & HWCAP_ASIMDDP))
        return ggml_mul_mat(ctx, w, x);
    if (!packed || packed->src[0] != x) {
        packed = ggml_set_name(ggml_custom_4d(ctx, GGML_TYPE_I8, sizeof(Activations), k / 32, 1, 1, &x, 1, pack5,
                                              GGML_N_TASKS_MAX, nullptr),
                               "feat_pack5");
        ++packs;
    }
    ++hits;
    ggml_tensor* args[] = {w, packed};
    return ggml_set_name(ggml_custom_4d(ctx, GGML_TYPE_F32, m, 5, 1, 1, args, 2, dot5, GGML_N_TASKS_MAX, nullptr),
                         "feat_sdot_q8x5");
}
}  // namespace voxcpm
#else
namespace voxcpm {
ggml_tensor* FeatMatmul::project(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x) {
    return ggml_mul_mat(ctx, w, x);
}
}  // namespace voxcpm
#endif
