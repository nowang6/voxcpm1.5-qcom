/**
 * @file prefill.cpp
 * @brief VoxCPM Prompt Prefill 编排（阶段⑤'）实现
 *
 * 九步编排详见 prefill.h 文件头。因果 mask 构造逐行复刻上游
 * scale → F16），单图完成 ①~⑨（base/residual 的 KV 写入经 sinks expand）。
 */

#include "voxcpm/prefill.h"

#include <cstdio>

#include "ggml-cpu.h"
#include "p0-options.h"
#include "voxcpm/seq-qc.h"
#include "voxcpm/weight-store.h"

namespace voxcpm {

// 因果 mask 遮蔽值（F16 cast 后溢出为 -inf，flash_attn_ext s+mask 语义不变）
static constexpr float kCausalMaskNeg = -1.0e9f;

// =============================================================================
// PrefillConfig::load_from_store
// =============================================================================

void PrefillConfig::load_from_store(const VoxCPMWeightStore& s) {
    uint32_t u = 0;
    float f = 0.0f;
    bool b = false;

    if (s.get_u32("voxcpm_dit_config_patch_size", u)) patch_size = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_vocab_size", u)) vocab_size = static_cast<int>(u);
    if (s.get_f32("voxcpm_lm_config_scale_emb", f)) scale_emb = f;
    if (s.get_bool("voxcpm_lm_config_use_mup", b)) use_mup = b;
    if (s.get_u32("voxcpm_lm_config_audio_start_token", u)) audio_start_token = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_max_length", u)) max_length = static_cast<int>(u);
}

// =============================================================================
// load_from_store - embed_tokens + 配置
// =============================================================================

bool PrefillModel::load_from_store(const std::shared_ptr<VoxCPMWeightStore>& store) {
    if (!store || !store->owns_storage()) {
        return false;
    }
    config_.load_from_store(*store);
    if (config_.patch_size != 4) {
        std::fprintf(stderr, "[Prefill] VoxCPM1.5 要求 patch_size=4，GGUF 读取值为 %d\n", config_.patch_size);
        return false;
    }

    embed_tokens_w_ = store->get_tensor("base_lm.embed_tokens.weight");
    if (!embed_tokens_w_) {
        std::fprintf(stderr, "[Prefill] 缺失权重 base_lm.embed_tokens.weight，请检查 VoxCPM1.5 统一 GGUF\n");
        return false;
    }
    const int64_t rows = embed_tokens_w_->ne[1];
    if (rows != config_.vocab_size) {
        std::fprintf(stderr, "[Prefill] embed_tokens 行数 %lld != vocab_size %d\n", static_cast<long long>(rows),
                     config_.vocab_size);
        return false;
    }
    return true;
}

// =============================================================================
// build_causal_mask - 全序列因果 mask（上游同款公式）
// =============================================================================

ggml_tensor* PrefillModel::build_causal_mask(ggml_context* ctx, ggml_tensor* pos, int seq_len) {
    // key_positions = arange(0, T) → [T, 1]；query_positions = pos → [1, T]
    ggml_tensor* key_pos = ggml_reshape_2d(ctx, ggml_arange(ctx, 0.0f, static_cast<float>(seq_len), 1.0f), seq_len, 1);
    ggml_tensor* query_pos = ggml_reshape_2d(ctx, ggml_cast(ctx, pos, GGML_TYPE_F32), 1, seq_len);

    ggml_tensor* target = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, seq_len, seq_len);
    ggml_tensor* key_grid = ggml_repeat(ctx, key_pos, target);
    ggml_tensor* query_grid = ggml_repeat(ctx, query_pos, target);

    // step(key - query - 0.5)：对角线含入（self 可见），future → 1
    ggml_tensor* mask = ggml_sub(ctx, key_grid, query_grid);
    mask = ggml_add(ctx, mask, ggml_arange(ctx, -0.5f, 0.5f, 1.0f));
    mask = ggml_step(ctx, mask);
    mask = ggml_scale(ctx, mask, kCausalMaskNeg);
    // flash_attn_ext 断言 mask F16 + contiguous + ne = [S_k, S_q]
    return ggml_cont(ctx, ggml_cast(ctx, mask, GGML_TYPE_F16));
}

// =============================================================================
// forward - 九步单图组图
// =============================================================================

AudioSuffix audio_suffix(const std::vector<float>& text, const std::vector<float>& mask,
                         const std::vector<float>& features, size_t width) {
    if (!width || text.size() != mask.size() || features.size() / width != mask.size() || features.size() % width)
        return {0, 0, "shape"};
    int begin = 0;
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] == 1 && text[i] == 0) continue;
        if (mask[i] != 0 || text[i] != 1) return {0, 0, "mask"};
        if (i != static_cast<size_t>(begin)) return {0, 0, "non-contiguous"};
        for (size_t j = 0; j < width; ++j)
            if (!text_feature_zero(features[i * width + j])) return {0, 0, "nonzero-text"};
        ++begin;
    }
    int count = static_cast<int>(mask.size()) - begin;
    return {begin, count, count ? "suffix" : "no-audio"};
}
PrefillOutputs PrefillModel::forward(VoxCPMContext& ctx, ggml_tensor* token_ids, ggml_tensor* text_mask,
                                     ggml_tensor* feat_mask, ggml_tensor* feat, AudioSuffix audio) const {
    ggml_context* g = ctx.raw_context();
    const int H = base_.config().hidden_size;
    const int T = static_cast<int>(feat->ne[2]);
    const int max_length = base_.config().max_length;

    VOXCPM_ASSERT(token_ids->type == GGML_TYPE_I32 && token_ids->ne[0] == T);
    VOXCPM_ASSERT(text_mask->ne[0] == T && feat_mask->ne[0] == T);
    VOXCPM_ASSERT(feat->ne[0] == feat_.config().in_dim && feat->ne[1] == config_.patch_size);
    VOXCPM_ASSERT(T > 1 && T <= max_length && T <= prefill_max_len);

    PrefillOutputs out;

    // ① feat_embed = enc_to_lm_proj(feat_encoder(feat))
    const bool enabled = p0_enabled("VOXCPM_PREFILL_AUDIO_ONLY");
    const bool valid = audio.begin >= 0 && audio.begin < T && audio.count == T - audio.begin;
    int start = enabled && valid ? audio.begin : 0;
    if (enabled && !valid) std::fprintf(stderr, "[Prefill] WARNING: AUDIO_ONLY 回退全长，原因=%s\n", audio.reason);
    // 保留能复现全长图点积归约的最短后缀。
    if (ggml_cpu_has_matmul_int8()) {
        const int s = config_.patch_size + 1;
        while (start > 0 && !feat_.suffix_matches(T * s, (T - start) * s)) --start;
    }
    std::fprintf(stderr, "[Prefill] audio_only=%s T=%d A=%d begin=%d encoded=%d columns=%d\n",
                 !enabled                ? "off"
                 : valid || !audio.count ? audio.reason
                                         : "bounds",
                 T, audio.count, audio.begin, T - start, (T - start) * (config_.patch_size + 1));
    auto* input = start ? ggml_view_3d(g, feat, feat->ne[0], feat->ne[1], T - start, feat->nb[1], feat->nb[2],
                                       start * feat->nb[2])
                        : feat;
    const auto fo = feat_.forward_step(ctx, input, true, T);
    out.feat_encoder_out = ggml_cont(g, fo.feat_hidden);
    out.feat_embed = fo.curr_embed;
    if (start) {
        out.feat_encoder_out = ggml_pad_ext(g, out.feat_encoder_out, 0, 0, start, 0, 0, 0, 0, 0);
        out.feat_embed = ggml_pad_ext(g, out.feat_embed, 0, 0, start, 0, 0, 0, 0, 0);
    }

    // ② text_embed = embed_tokens(text_token) * scale_emb（use_mup=false → 1.0）
    ggml_tensor* text_embed = ggml_get_rows(g, embed_tokens_w_, token_ids);
    if (config_.use_mup) {
        text_embed = ggml_scale(g, text_embed, config_.scale_emb);
    }

    // 1D mask 广播到 [H, T]
    ggml_tensor* tm_b = ggml_repeat(g, ggml_reshape_2d(g, text_mask, 1, T), ggml_new_tensor_2d(g, GGML_TYPE_F32, H, T));
    ggml_tensor* fm_b = ggml_repeat(g, ggml_reshape_2d(g, feat_mask, 1, T), ggml_new_tensor_2d(g, GGML_TYPE_F32, H, T));

    // ③ combined = text_mask·text_embed + feat_mask·feat_embed
    out.combined_embed = ggml_add(g, ggml_mul(g, tm_b, text_embed), ggml_mul(g, fm_b, out.feat_embed));

    // 全序列因果 mask + 全序列位置（pos_seq_tensor_ 前缀 view，= arange(T)）
    ggml_tensor* pos = ggml_view_1d(g, base_.pos_seq_tensor(), T, 0);
    ggml_tensor* mask = build_causal_mask(g, pos, T);

    // ④⑤ base_lm 全序列因果前向 + KV 灌装
    out.enc_outputs_raw = base_.forward_seq(ctx, out.combined_embed, mask, T, 0, out.sinks);

    // ⑥ fsq 全位置计算后按 mask 回混（音频位 fsq、文本位原值）
    out.fsq_outputs = base_.forward_fsq(ctx, out.enc_outputs_raw);
    out.enc_outputs = ggml_add(g, ggml_mul(g, fm_b, out.fsq_outputs), ggml_mul(g, tm_b, out.enc_outputs_raw));

    // ⑦ lm_hidden = enc_outputs[:, -1]（末位为音频位 → fsq 后值）
    out.lm_hidden = ggml_cont(g, ggml_view_1d(g, out.enc_outputs, H, static_cast<size_t>(T - 1) * H * sizeof(float)));

    // ⑧ residual_inputs = enc_outputs + feat_mask·feat_embed（仅音频位加）
    out.residual_inputs = ggml_add(g, out.enc_outputs, ggml_mul(g, fm_b, out.feat_embed));

    // ⑨ residual_lm 全序列因果前向 + KV 灌装
    out.residual_outputs = residual_.forward_seq(ctx, out.residual_inputs, mask, T, 0, out.sinks);
    out.residual_hidden =
        ggml_cont(g, ggml_view_1d(g, out.residual_outputs, H, static_cast<size_t>(T - 1) * H * sizeof(float)));

    return out;
}

}  // namespace voxcpm
