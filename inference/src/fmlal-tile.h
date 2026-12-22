#pragma once
#include <arm_neon.h>
namespace voxcpm {
inline float16x8_t load_half(const ggml_fp16_t* p) {
    return vreinterpretq_f16_u16(vld1q_u16(p));
}

// F16x9 打包布局。K 为 kF16x9PackK 时，每列的 K 维按 kF16x9PackGroup 个半精度分组，
// 前 kF16x9PackCols 列与其余列分成两组，组内按 (列, K 组) 交错写出 y[i * kF16x9PackGroup]，
// 减少 FMLAL 的长步幅读取；其他 K 按列连续。pack_f16 的写出与 tile<Packed> 的读取
// 共用以下常量和偏移，二者必须同源。
constexpr int kF16x9PackK = 4096;
constexpr int kF16x9PackCols = 5;
constexpr int kF16x9PackGroup = 8;

inline bool f16x9_packed(int k) {
    return k == kF16x9PackK;
}
// 打包后第 t 列（组内）、K 块起点 j 的读偏移；cols 为该组的列数。
inline int f16x9_pack_offset(int j, int cols, int t) {
    return j * cols + t * kF16x9PackGroup;
}

// 分成 5+4 列，每组最多 20 个累加器，避免 36 个向量同时活跃。
template <int Cols, bool Packed = false>
inline void tile(const ggml_fp16_t* weights, const ggml_fp16_t* input, float* out, int64_t row, int k, int64_t n) {
    float32x4_t sum[Cols][4] = {};
    const auto* w = weights + row * k;
    for (int j = 0; j < k; j += 16) {
        const auto a = load_half(w + j);
        const auto b = load_half(w + j + 8);
#pragma GCC unroll 5
        for (int t = 0; t < Cols; ++t) {
            const auto u = load_half(input + (Packed ? f16x9_pack_offset(j, Cols, t) : t * k + j));
            const auto v = load_half(input + (Packed ? f16x9_pack_offset(j + 8, Cols, t) : t * k + j + 8));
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
