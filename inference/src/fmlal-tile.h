#pragma once
#include <arm_neon.h>
namespace voxcpm {
inline float16x8_t load_half(const ggml_fp16_t* p) {
    return vreinterpretq_f16_u16(vld1q_u16(p));
}

// 分成 5+4 列，每组最多 20 个累加器，避免 36 个向量同时活跃。
template <int Cols>
inline void tile(const ggml_fp16_t* weights, const ggml_fp16_t* input, float* out, int64_t row, int k, int64_t n) {
    float32x4_t sum[Cols][4] = {};
    const auto* w = weights + row * k;
    for (int j = 0; j < k; j += 16) {
        const auto a = load_half(w + j);
        const auto b = load_half(w + j + 8);
#pragma GCC unroll 5
        for (int t = 0; t < Cols; ++t) {
            const auto u = load_half(input + t * k + j);
            const auto v = load_half(input + t * k + j + 8);
            sum[t][0] = vfmlalq_low_f16(sum[t][0], a, u);
            sum[t][1] = vfmlalq_high_f16(sum[t][1], a, u);
            sum[t][2] = vfmlalq_low_f16(sum[t][2], b, v);
            sum[t][3] = vfmlalq_high_f16(sum[t][3], b, v);
        }
    }
#pragma GCC unroll 5
    for (int t = 0; t < Cols; ++t) {
        auto lo = vaddq_f32(sum[t][0], sum[t][2]);
        auto hi = vaddq_f32(sum[t][1], sum[t][3]);
        out[t * n + row] = vaddvq_f32(vaddq_f32(lo, hi));
    }
}
}  // namespace voxcpm
