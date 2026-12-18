/**
 * @file dit-requantize.cpp
 * @brief F16 → 行级 Q8_0 派生实现（DiT Stage 5）
 *
 * 算法与 AudioVAE Stage 4b 的 reorder_convt_weight_q8_0 同形
 * （src/audio-vae.cpp:744-806）：per-row per-32-block amax → scale = amax/127
 * → clamp int8。差异：源 dtype 是 F16（而非 Q4_0），无需 dequant step。
 *
 * 数据布局对齐：ggml Q8_0 内部 row 字节布局 = N/32 块 × 34 字节
 * (F16 scale + 32 int8)，与本函数输出 byte-exact 一致；可直接 memcpy 到
 * ggml_new_tensor_2d(..., GGML_TYPE_Q8_0, N, K)->data。
 */

#include "voxcpm/dit-requantize.h"

#include <cmath>
#include <cstdio>
#include <cstring>

#include "ggml.h"

namespace voxcpm {

bool requantize_f16_to_q8_0(const ggml_tensor* src, std::vector<uint8_t>& out) {
    if (src == nullptr) {
        std::fprintf(stderr, "[dit-requantize] null tensor\n");
        return false;
    }
    if (src->type != GGML_TYPE_F16) {
        std::fprintf(stderr, "[dit-requantize] src must be F16, got type=%d\n", static_cast<int>(src->type));
        return false;
    }
    if (ggml_n_dims(src) != 2) {
        std::fprintf(stderr, "[dit-requantize] src must be 2D, got n_dims=%d\n", ggml_n_dims(src));
        return false;
    }
    const int64_t N = src->ne[0];
    const int64_t K = src->ne[1];
    if (N % 32 != 0) {
        std::fprintf(stderr, "[dit-requantize] ne[0]=%lld not multiple of 32\n", static_cast<long long>(N));
        return false;
    }
    if (src->data == nullptr) {
        std::fprintf(stderr, "[dit-requantize] src has no data buffer\n");
        return false;
    }

    const int64_t n_blocks_per_row = N / 32;
    const size_t total_bytes = static_cast<size_t>(K) * static_cast<size_t>(n_blocks_per_row) * 34u;
    out.resize(total_bytes);

    const auto* f16_base = static_cast<const uint16_t*>(src->data);

    for (int64_t k = 0; k < K; ++k) {
        const uint16_t* row_in = f16_base + static_cast<size_t>(k) * N;
        uint8_t* row_out = out.data() + static_cast<size_t>(k) * static_cast<size_t>(n_blocks_per_row) * 34u;

        for (int64_t b = 0; b < n_blocks_per_row; ++b) {
            const uint16_t* blk_in = row_in + b * 32;
            uint8_t* blk_out = row_out + static_cast<size_t>(b) * 34u;

            // pass 1：amax（32 个 F16 → F32）
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                const float v = ggml_fp16_to_fp32(blk_in[i]);
                vals[i] = v;
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }

            // scale = amax / 127；amax == 0 → scale = 0 → 所有 q = 0
            const float scale = amax / 127.0f;
            const ggml_fp16_t scale_f16 = ggml_fp32_to_fp16(scale);
            std::memcpy(blk_out, &scale_f16, sizeof(ggml_fp16_t));

            // pass 2：quantize → int8
            const float inv_scale = scale > 0.0f ? 1.0f / scale : 0.0f;
            int8_t q[32];
            for (int i = 0; i < 32; ++i) {
                const float x = vals[i] * inv_scale;
                // lrintf 与 round-to-nearest-even 等价；ggml 内置 Q8_0 quant
                // 实现亦用 std::nearbyintf
                float r = std::nearbyintf(x);
                if (r > 127.0f) r = 127.0f;
                if (r < -128.0f) r = -128.0f;
                q[i] = static_cast<int8_t>(r);
            }
            std::memcpy(blk_out + 2, q, 32);
        }
    }
    return true;
}

bool requantize_f16_to_q4_0(const ggml_tensor* src, std::vector<uint8_t>& out) {
    if (src == nullptr) {
        std::fprintf(stderr, "[dit-requantize] null tensor\n");
        return false;
    }
    if (src->type != GGML_TYPE_F16) {
        std::fprintf(stderr, "[dit-requantize] src must be F16, got type=%d\n", static_cast<int>(src->type));
        return false;
    }
    if (ggml_n_dims(src) != 2) {
        std::fprintf(stderr, "[dit-requantize] src must be 2D, got n_dims=%d\n", ggml_n_dims(src));
        return false;
    }
    const int64_t N = src->ne[0];
    const int64_t K = src->ne[1];
    if (N % 32 != 0) {
        std::fprintf(stderr, "[dit-requantize] ne[0]=%lld not multiple of 32\n", static_cast<long long>(N));
        return false;
    }
    if (src->data == nullptr) {
        std::fprintf(stderr, "[dit-requantize] src has no data buffer\n");
        return false;
    }

    const int64_t n_blocks_per_row = N / 32;
    const size_t total_bytes = static_cast<size_t>(K) * static_cast<size_t>(n_blocks_per_row) * 18u;
    out.resize(total_bytes);

    const auto* f16_base = static_cast<const uint16_t*>(src->data);

    for (int64_t k = 0; k < K; ++k) {
        const uint16_t* row_in = f16_base + static_cast<size_t>(k) * N;
        uint8_t* row_out = out.data() + static_cast<size_t>(k) * static_cast<size_t>(n_blocks_per_row) * 18u;

        for (int64_t b = 0; b < n_blocks_per_row; ++b) {
            const uint16_t* blk_in = row_in + b * 32;
            uint8_t* blk_out = row_out + static_cast<size_t>(b) * 18u;

            // 与 quantize_row_q4_0_ref 完全同构（ggml-quants.c:113-146）：
            // max 取绝对值最大元素的带符号值，d = max / -8。
            float amax = 0.0f;
            float max = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                const float v = ggml_fp16_to_fp32(blk_in[i]);
                vals[i] = v;
                const float av = std::fabs(v);
                if (av > amax) {
                    amax = av;
                    max = v;
                }
            }
            const float d = amax > 0.0f ? max / -8.0f : 0.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            const ggml_fp16_t d_f16 = ggml_fp32_to_fp16(d);
            std::memcpy(blk_out, &d_f16, sizeof(ggml_fp16_t));

            // ggml Q4_0 半字节布局：元素 j → 字节 j 低半字节，元素 j+16 → 高半字节
            for (int l = 0; l < 16; ++l) {
                const float x0 = vals[l] * id;
                const float x1 = vals[l + 16] * id;
                // +8.5 截断即 round-to-nearest（[0,15] 半字节）
                int xi0 = static_cast<int>(x0 + 8.5f);
                int xi1 = static_cast<int>(x1 + 8.5f);
                if (xi0 > 15) xi0 = 15;
                if (xi1 > 15) xi1 = 15;
                if (xi0 < 0) xi0 = 0;
                if (xi1 < 0) xi1 = 0;
                blk_out[2 + l] = static_cast<uint8_t>((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
            }
        }
    }
    return true;
}

bool requantize_q8_0_to_q4_0(const ggml_tensor* src, std::vector<uint8_t>& out) {
    if (src == nullptr) {
        std::fprintf(stderr, "[dit-requantize] null tensor\n");
        return false;
    }
    if (src->type != GGML_TYPE_Q8_0) {
        std::fprintf(stderr, "[dit-requantize] src must be Q8_0, got type=%d\n", static_cast<int>(src->type));
        return false;
    }
    if (ggml_n_dims(src) != 2) {
        std::fprintf(stderr, "[dit-requantize] src must be 2D, got n_dims=%d\n", ggml_n_dims(src));
        return false;
    }
    const int64_t N = src->ne[0];
    const int64_t K = src->ne[1];
    if (N % 32 != 0) {
        std::fprintf(stderr, "[dit-requantize] ne[0]=%lld not multiple of 32\n", static_cast<long long>(N));
        return false;
    }
    if (src->data == nullptr) {
        std::fprintf(stderr, "[dit-requantize] src has no data buffer\n");
        return false;
    }

    const int64_t n_blocks_per_row = N / 32;
    const size_t total_bytes = static_cast<size_t>(K) * static_cast<size_t>(n_blocks_per_row) * 18u;
    out.resize(total_bytes);

    // ggml Q8_0 块布局：2B F16 d + 32B int8；Q8_0 → F32 反量化 = d * q
    const auto* q8_base = static_cast<const uint8_t*>(src->data);

    for (int64_t k = 0; k < K; ++k) {
        const uint8_t* row_in = q8_base + static_cast<size_t>(k) * static_cast<size_t>(n_blocks_per_row) * 34u;
        uint8_t* row_out = out.data() + static_cast<size_t>(k) * static_cast<size_t>(n_blocks_per_row) * 18u;

        for (int64_t b = 0; b < n_blocks_per_row; ++b) {
            const uint8_t* blk_in = row_in + static_cast<size_t>(b) * 34u;
            uint8_t* blk_out = row_out + static_cast<size_t>(b) * 18u;

            ggml_fp16_t d8_f16;
            std::memcpy(&d8_f16, blk_in, sizeof(ggml_fp16_t));
            const float d8 = ggml_fp16_to_fp32(d8_f16);
            const int8_t* q8 = reinterpret_cast<const int8_t*>(blk_in + 2);
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                vals[i] = d8 * static_cast<float>(q8[i]);
            }

            // 以下与 requantize_f16_to_q4_0 块级代码同构
            // （quantize_row_q4_0_ref 同构：max 带符号，d = max / -8）
            float amax = 0.0f;
            float max = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float av = std::fabs(vals[i]);
                if (av > amax) {
                    amax = av;
                    max = vals[i];
                }
            }
            const float d = amax > 0.0f ? max / -8.0f : 0.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            const ggml_fp16_t d_f16 = ggml_fp32_to_fp16(d);
            std::memcpy(blk_out, &d_f16, sizeof(ggml_fp16_t));

            for (int l = 0; l < 16; ++l) {
                const float x0 = vals[l] * id;
                const float x1 = vals[l + 16] * id;
                int xi0 = static_cast<int>(x0 + 8.5f);
                int xi1 = static_cast<int>(x1 + 8.5f);
                if (xi0 > 15) xi0 = 15;
                if (xi1 > 15) xi1 = 15;
                if (xi0 < 0) xi0 = 0;
                if (xi1 < 0) xi1 = 0;
                blk_out[2 + l] = static_cast<uint8_t>((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
            }
        }
    }
    return true;
}

}  // namespace voxcpm
