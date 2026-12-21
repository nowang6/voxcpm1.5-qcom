/**
 * @file vae_stream_layout.h
 * @brief 增量流式 VAE 的 z 拼装（TtsEngine compose_vae_z / vae_warmup 的纯数据部分）
 *
 * 自 tts_engine.cpp 提取，生产路径与 tests/vae_stream_layout_test.cpp 共用同一实现。
 * patches 元素为 ct 布局 [C, P]（flat[c + p·C]，≡ torch latent.transpose(1,2)）；
 * z 为 L2 [C, T] 列主序（flat[c·t_tot + col]）。引擎仍负责图输入写入、compute 与状态回采。
 * 不依赖 ggml。
 */

#ifndef VOXCPM_VAE_STREAM_LAYOUT_H
#define VOXCPM_VAE_STREAM_LAYOUT_H

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace voxcpm {
namespace vae_stream_layout {

// 历史前缀帧数是模型结构常量：decoder model.0 深度卷积 k7、pad 3 ⇒ 6 帧因果左邻域。
// tts_engine.cpp 用 static_assert 绑定到 AudioVAE::kStreamLatentHistory；与 patch_size 无关。
constexpr int kLatentHistory = 6;

// 稳态 z：[C, kLatentHistory + t_new]，t_new 为稳态图每次解的新帧数（P·N）。
// 新帧恒取 patches 尾部 n_real 个 patch：pad_zeros_after=false（正常）贴新区尾部，
// state_out 尾段恰终止于真实末帧；=true（flush）贴新区头部 + 尾部补零，补零列不扰动
// 前面输出。历史前缀（列 0..5）= 新帧前 6 帧，流首前置零由预置全零覆盖。
inline void compose_steady(const std::vector<std::vector<float>>& patches, int patch_size, int channels,
                           int n_real_patches, bool pad_zeros_after, int t_new, std::vector<float>& z) {
    const int t_tot = kLatentHistory + t_new;
    z.assign(static_cast<size_t>(channels) * t_tot, 0.0f);
    const int total_frames = static_cast<int>(patches.size()) * patch_size;
    const int new_frames = patch_size * n_real_patches;
    const int new_vf_begin = total_frames - new_frames;
    auto write_frame = [&](int vf, int col) {
        const std::vector<float>& src = patches[static_cast<size_t>(vf / patch_size)];
        for (int c = 0; c < channels; ++c)
            z[static_cast<size_t>(c) * t_tot + col] =
                src[static_cast<size_t>(c) + static_cast<size_t>(vf % patch_size) * channels];
    };
    for (int tau = 0; tau < new_frames; ++tau) {
        const int col = pad_zeros_after ? kLatentHistory + tau : t_tot - new_frames + tau;
        const int vf = new_vf_begin + tau;
        if (vf < 0 || vf >= total_frames) continue;  // 流首前置零 / 越界（保持零）
        write_frame(vf, col);
    }
    // flush（pad_after=true）时历史同样需要填（新帧在新区头部，其 taps 仍覆盖前 6 帧）。
    for (int h = 0; h < kLatentHistory; ++h) {
        const int vf = new_vf_begin - kLatentHistory + h;
        if (vf < 0 || vf >= total_frames) continue;  // 流首前置零（保持零）
        write_frame(vf, h);
    }
    static const bool dbg = [] {
        const char* e = std::getenv("VOXCPM_STREAM_DEBUG");
        return e && e[0] == '1';
    }();
    if (dbg) {
        std::fprintf(stderr, "[compose_z] n_real=%d pad_after=%d t_tot=%d total=%d nz_cols:", n_real_patches,
                     static_cast<int>(pad_zeros_after), t_tot, total_frames);
        for (int col = 0; col < t_tot; ++col) {
            double s = 0;
            for (int c = 0; c < channels; ++c) s += std::fabs(z[static_cast<size_t>(c) * t_tot + col]);
            if (s > 1e-9) std::fprintf(stderr, " %d", col);
        }
        std::fprintf(stderr, "\n");
    }
}

// 预热 z：[C, kLatentHistory + 2·P]，新区恰好为两个提示 patch（patches[0]=p₋₂, patches[1]=p₋₁），
// 历史前缀全零（流首语义）。
inline void compose_warmup(const std::vector<std::vector<float>>& patches, int patch_size, int channels,
                           std::vector<float>& z) {
    const int t_new = 2 * patch_size;
    const int t_tot = kLatentHistory + t_new;
    z.assign(static_cast<size_t>(channels) * t_tot, 0.0f);
    for (int vf = 0; vf < t_new; ++vf) {
        const std::vector<float>& src = patches[static_cast<size_t>(vf / patch_size)];
        for (int c = 0; c < channels; ++c)
            z[static_cast<size_t>(c) * t_tot + kLatentHistory + vf] =
                src[static_cast<size_t>(c) + static_cast<size_t>(vf % patch_size) * channels];
    }
}

// 未变速有效采样数 = n_real 个 patch × patch_len（decode_vae_input 的裁剪长度）。
inline size_t valid_samples(int n_real_patches, int patch_len) {
    return static_cast<size_t>(n_real_patches) * static_cast<size_t>(patch_len);
}

}  // namespace vae_stream_layout
}  // namespace voxcpm

#endif  // VOXCPM_VAE_STREAM_LAYOUT_H
