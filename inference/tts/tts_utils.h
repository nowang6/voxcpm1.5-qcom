/**
 * @file tts_utils.h
 * @brief tts-bin 通用小工具（计时统计 / x0 噪声 / KV 清零），自 tts.cpp 提取
 */

#ifndef VOXCPM_TTS_UTILS_H
#define VOXCPM_TTS_UTILS_H

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"

// =============================================================================
// 计时（chain_m4.cpp 同款）
// =============================================================================

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline void print_ms_stats(const char* tag, std::vector<double> v, double audio_ms) {
    if (v.empty()) return;
    std::sort(v.begin(), v.end());
    double sum = 0.0;
    for (double x : v) sum += x;
    std::fprintf(stderr, "    [%s] n=%zu min=%.1f p50=%.1f mean=%.1f max=%.1f ms", tag, v.size(), v.front(),
                 v[v.size() / 2], sum / v.size(), v.back());
    if (audio_ms > 0.0) std::fprintf(stderr, "  RTF(equiv)=%.2f", sum / v.size() / audio_ms);
    std::fprintf(stderr, "\n");
}

// =============================================================================
// x0 噪声（mt19937_64 + Box-Muller；不预乘 temperature，图内 ggml_scale）
// =============================================================================

struct NormalRng {
    std::mt19937_64 eng;
    std::uniform_real_distribution<float> u01{0.0f, 1.0f};
    bool has_spare = false;
    float spare = 0.0f;

    explicit NormalRng(uint64_t seed)
        : eng(seed) {}

    float next() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        float u1, u2;
        do {
            u1 = u01(eng);
        } while (u1 <= 1e-12f);
        u2 = u01(eng);
        const float r = std::sqrt(-2.0f * std::log(u1));
        const float th = 2.0f * 3.14159265358979323846f * u2;
        spare = r * std::sin(th);
        has_spare = true;
        return r * std::cos(th);
    }
};

// =============================================================================
// KV 清零（prefill_forward.cpp:425-432 同款；[T, max_length) 必须干净）
// =============================================================================

template <typename Model>
void kv_clear(Model& model) {
    for (int i = 0; i < model.config().n_layer; ++i) {
        ggml_backend_tensor_memset(model.kv_k(i), 0, 0, ggml_nbytes(model.kv_k(i)));
        ggml_backend_tensor_memset(model.kv_v(i), 0, 0, ggml_nbytes(model.kv_v(i)));
    }
}

#endif  // VOXCPM_TTS_UTILS_H
