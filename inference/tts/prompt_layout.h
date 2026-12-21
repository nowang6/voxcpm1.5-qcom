/**
 * @file prompt_layout.h
 * @brief 参考音色 latent 与 Prefill 输入的布局变换（TtsEngine §4/§6 的纯数据部分）
 *
 * 自 tts_engine.cpp 的 build_prefill_inputs / slice_first_frame_cond 提取，生产路径与
 * tests/prompt_feat_test.cpp 共用同一实现。只含数据变换与判定：校验函数返回空串表示
 * 通过，诊断文本与原 die 文案一致；资源所有权、建图与执行顺序仍留在引擎。不依赖 ggml。
 */

#ifndef VOXCPM_PROMPT_LAYOUT_H
#define VOXCPM_PROMPT_LAYOUT_H

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../io_utils.h"

namespace voxcpm {
namespace prompt_layout {

// prompt_feat [T_a, P, C] 的形状校验：空串表示通过，否则为 die 文本。
inline std::string check_shape(const vio::NpyArray& a, int patch_size, int in_dim, const std::string& path) {
    if (a.empty() || a.shape.size() != 3 || a.dim(1) != patch_size || a.dim(2) != in_dim)
        return "prompt_feat 形状不是 [T_a," + std::to_string(patch_size) + "," + std::to_string(in_dim) +
               "]（音色 latent npz，如 record_mock 的 prefill.npz）: " + path;
    return {};
}

// 流式前垫与首帧 cond 至少需要 2 个 patch。
inline std::string check_min_patches(int64_t prompt_feat_len) {
    if (prompt_feat_len < 2) return "prompt_feat 不足 2 patch（流式前垫需要），暂不支持";
    return {};
}

// 逐元素拷贝成确定的行主序 [T_a, P, C]：flat[(j·P + p)·C + c]，兼容 C 序与 F 序（列主序）输入。
inline std::vector<float> to_rowmajor(const vio::NpyArray& a, int patch_size, int in_dim) {
    const int64_t t_a = a.dim(0);
    std::vector<float> out(static_cast<size_t>(t_a) * static_cast<size_t>(patch_size) * in_dim);
    for (int64_t j = 0; j < t_a; ++j)
        for (int p = 0; p < patch_size; ++p)
            for (int c = 0; c < in_dim; ++c) {
                const size_t src = a.fortran_order ? static_cast<size_t>(j) + static_cast<size_t>(t_a) * p +
                                                         static_cast<size_t>(t_a) * patch_size * c
                                                   : (static_cast<size_t>(j) * patch_size + p) * in_dim + c;
                out[(static_cast<size_t>(j) * patch_size + p) * in_dim + c] = a.data[src];
            }
    return out;
}

// 序列长度（lm/prefill.py:42-88）：text = ids ++ [audio_start] 共 L 位，
// feat = L 行零 ⊕ prompt_feat（T_a），总长 T = L + T_a。
struct Layout {
    int text_length = 0;
    int prompt_feat_len = 0;
    int prefill_len = 0;
};

inline Layout layout(size_t n_text_ids, int prompt_feat_len) {
    Layout l;
    l.text_length = static_cast<int>(n_text_ids) + 1;
    l.prompt_feat_len = prompt_feat_len;
    l.prefill_len = l.text_length + prompt_feat_len;
    return l;
}

// prefill 长度上限：分块 prefill 未实现（prefill_max_len），且不得超过 KV 容量。
inline std::string check_prefill_len(const Layout& l, int prefill_max_len, int kv_max_length) {
    if (l.prefill_len > prefill_max_len)
        return "prefill 序列长 " + std::to_string(l.prefill_len) + " > kPrefillMaxSeq(" +
               std::to_string(prefill_max_len) + ")，分块 prefill 未实现";
    if (l.prefill_len > kv_max_length) return "prefill 序列长超过 KV 容量";
    return {};
}

// 混合序列输入：tok_text 前 L 位为 text_ids（须已含 audio_start，长度 == L），其后为 0；
// text_mask / feat_mask 互斥 one-hot；feat_in 的文本段全零，音频段直拷行主序 prompt_feat。
struct PrefillInputs {
    std::vector<int32_t> tok_text;
    std::vector<float> text_mask;
    std::vector<float> feat_mask;
    std::vector<float> feat_in;
};

inline PrefillInputs compose(const std::vector<int32_t>& text_ids, const Layout& l, int patch_size, int in_dim,
                             const std::vector<float>& pf_rm) {
    PrefillInputs in;
    const size_t n = static_cast<size_t>(l.prefill_len);
    const size_t cpl = static_cast<size_t>(patch_size) * static_cast<size_t>(in_dim);
    in.tok_text.assign(n, 0);
    in.text_mask.assign(n, 0.0f);
    in.feat_mask.assign(n, 1.0f);
    in.feat_in.assign(n * cpl, 0.0f);
    for (int i = 0; i < l.text_length; ++i) {
        in.tok_text[static_cast<size_t>(i)] = text_ids[static_cast<size_t>(i)];
        in.text_mask[static_cast<size_t>(i)] = 1.0f;
        in.feat_mask[static_cast<size_t>(i)] = 0.0f;
    }
    std::memcpy(in.feat_in.data() + static_cast<size_t>(l.text_length) * cpl, pf_rm.data(),
                static_cast<size_t>(l.prompt_feat_len) * cpl * sizeof(float));
    return in;
}

// 单 patch → ggml ne=[C, P] 列主序：flat[c + p·C] = pf_rm[(j·P + p)·in_dim + c]。
inline std::vector<float> patch_ct(const std::vector<float>& pf_rm, int j, int patch_size, int in_dim, int channels) {
    std::vector<float> v(static_cast<size_t>(channels) * patch_size);
    for (int c = 0; c < channels; ++c)
        for (int p = 0; p < patch_size; ++p)
            v[static_cast<size_t>(c) + static_cast<size_t>(p) * channels] =
                pf_rm[(static_cast<size_t>(j) * patch_size + p) * in_dim + c];
    return v;
}

// 首帧条件：cond 为最后一个 patch；预热前垫按时间顺序取最后两个 patch（p₋₂, p₋₁）。
struct FirstFrame {
    std::vector<float> prefix_cond;
    std::vector<float> warmup[2];
};

inline FirstFrame slice_first_frame(const std::vector<float>& pf_rm, int prompt_feat_len, int patch_size, int in_dim,
                                    int channels) {
    FirstFrame f;
    f.prefix_cond = patch_ct(pf_rm, prompt_feat_len - 1, patch_size, in_dim, channels);
    f.warmup[0] = patch_ct(pf_rm, prompt_feat_len - 2, patch_size, in_dim, channels);
    f.warmup[1] = f.prefix_cond;
    return f;
}

}  // namespace prompt_layout
}  // namespace voxcpm

#endif  // VOXCPM_PROMPT_LAYOUT_H
