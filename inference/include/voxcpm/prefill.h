/**
 * @file prefill.h
 * @brief VoxCPM Prompt Prefill 编排（阶段⑤'）
 *
 * 将 prompt 文本 token 序列 + prompt 特征序列一次性送入 base_lm（24 层）+
 * residual_lm（层数取自 GGUF）做全序列因果前向，灌装两套 KV cache，产出 lm_hidden /
 * residual_hidden 等自回归循环种子。
 *
 * 与 model-export/lm/prefill.py::PromptPrefill.forward 九步逐行对齐（组合式
 * 设计，无自有权重）：
 *   ① feat_embed   = enc_to_lm_proj(feat_encoder(feat))            [H,T]
 *   ② text_embed   = embed_tokens(text_token) * scale_emb          [H,T]
 *      （use_mup=false → scale_emb 恒 1.0，config 的 12 不生效）
 *   ③ combined     = text_mask·text_embed + feat_mask·feat_embed   [H,T]
 *   ④⑤ enc_raw     = base_lm.forward_seq(combined, causal_mask)    KV 灌装
 *   ⑥ enc          = fsq(enc_raw)·feat_mask + enc_raw·text_mask    回混
 *   ⑦ lm_hidden    = enc[:, -1]
 *   ⑧ residual_in  = enc + feat_mask·feat_embed
 *      res_raw     = residual_lm.forward_seq(residual_in, mask)     KV 灌装
 *   ⑨ residual_hidden = res_raw[:, -1]
 *
 * prefix_feat_cond（DiT 首帧 cond）与 context_patches（流式 VAE 上下文）是
 * feat 的纯尾部切片，不进图（调用方 host 侧直接取）。
 *
 * 对拍 golden 口径（assets/mock/prefill.npz，消费侧须知）：
 * - `prefill_base_in` = combined_embed、`prefill_base_out` = enc_outputs_raw；
 * - `fsq_raw` 是回混前的 fsq 全位置输出，回混后 enc = fsq_raw·feat_mask +
 *   prefill_base_out·text_mask 需消费侧重建；
 * - lm_init.npz 的 enc_last/res_last = raw 末位（非 fsq）。
 */

#ifndef VOXCPM_PREFILL_H
#define VOXCPM_PREFILL_H

#include "voxcpm/base-lm.h"
// ?#include "voxcpm/common.h"
#include <vector>

#include "voxcpm/context.h"
#include "voxcpm/feat-encoder.h"
#include "voxcpm/residual-lm.h"

namespace voxcpm {

class VoxCPMWeightStore;
inline constexpr bool text_feature_zero(float x) {
    return x >= -1e-6f && x <= 1e-6f;
}
struct AudioSuffix {
    int begin = 0, count = 0;
    const char* reason = "missing";
};
AudioSuffix audio_suffix(const std::vector<float>& text, const std::vector<float>& mask,
                         const std::vector<float>& features, size_t width);

// prefill 序列长度上限：
constexpr int prefill_max_len = 512;

// =============================================================================
// 配置（从 GGUF 读取 voxcpm_lm_config_* 键）
// =============================================================================

struct PrefillConfig {
    int patch_size = 0;  // 必须从同一 GGUF 的 DiT 配置读取
    int vocab_size = 73448;
    float scale_emb = 12.0f;  // use_mup=false 时不生效（乘 1.0）
    bool use_mup = false;
    int audio_start_token = 101;
    int max_length = 4096;  // 与 BaseLM/ResidualLM KV 容量一致

    /** 从 GGUF 元数据加载；patch_size 必填 */
    void load_from_store(const VoxCPMWeightStore& store);
};

// =============================================================================
// PrefillOutputs - 单图 10 个对拍输出 + KV 写入 sink
// =============================================================================

struct PrefillOutputs {
    ggml_tensor* feat_encoder_out = nullptr;  // [H, T] feat_encoder CLS 位（cont）
    ggml_tensor* feat_embed = nullptr;        // [H, T] enc_to_lm_proj(·)
    ggml_tensor* combined_embed = nullptr;    // [H, T] base_lm 全序列输入
    ggml_tensor* enc_outputs_raw = nullptr;   // [H, T] base_lm 末层 norm（fsq 前）
    ggml_tensor* fsq_outputs = nullptr;       // [H, T] fsq 全位置输出（回混前）
    ggml_tensor* enc_outputs = nullptr;       // [H, T] fsq 后按 mask 回混
    ggml_tensor* lm_hidden = nullptr;         // [H]    enc_outputs 末位
    ggml_tensor* residual_inputs = nullptr;   // [H, T]
    ggml_tensor* residual_outputs = nullptr;  // [H, T] residual_lm 末层 norm
    ggml_tensor* residual_hidden = nullptr;   // [H]    residual_outputs 末位
    /** KV cache 写入节点（每层 K 和 V 各一个 cpy），本图内无
     *  下游读取（kv_sync 依赖边除外），必须 build_forward_expand 进图 */
    std::vector<ggml_tensor*> sinks;
};

// =============================================================================
// PrefillModel - 组合 ③④⑤ 三模型的九步编排（不持有权重）
// =============================================================================

class PrefillModel {
   public:
    PrefillModel(BaseLMModel& base, ResidualLMModel& residual, FeatEncoderModel& feat)
        : base_(base), residual_(residual), feat_(feat) {}

    /** @brief 从共享 VoxCPMWeightStore 读取 embed_tokens + prefill 配置 */
    bool load_from_store(const std::shared_ptr<VoxCPMWeightStore>& store);

    /**
     * @brief Prefill 九步单图组图
     *
     * @param ctx        VoxCPMContext（图上下文，no_alloc=true；节点数 ~1k，
     *                   建议 max_nodes ≥ 4096）
     * @param token_ids  [T] I32（ggml_set_input 由调用方标记）
     * @param text_mask  [T] F32（ggml_set_input；与 feat_mask 互斥 one-hot）
     * @param feat_mask  [T] F32（ggml_set_input）
     * @param feat       [in_dim, P, T] F32（ggml_set_input；物理布局 =
     *                   torch [T, P, D] 行主序直拷）
     * @return 10 个输出 + KV sinks（调用方 ggml_set_output + build_forward_expand）
     */
    PrefillOutputs forward(VoxCPMContext& ctx, ggml_tensor* token_ids, ggml_tensor* text_mask, ggml_tensor* feat_mask,
                           ggml_tensor* feat, AudioSuffix audio = {}) const;

    const PrefillConfig& config() const {
        return config_;
    }

    /**
     * @brief 全序列因果 mask（上游 MiniCPMModel::create_causal_mask 同款）
     *
     * mask[i][j] = step(key_j - query_i - 0.5) × (-1e9) → F16 [T, T]
     * （对角线含入：self/past 可见、future 被 -1e9 遮蔽；F16 下即 -inf，
     * flash_attn_ext s+mask 路径上游已验证）
     *
     * @param pos [T] I32（query 绝对位置，取 pos_seq_tensor 前缀 view）
     */
    static ggml_tensor* build_causal_mask(ggml_context* ctx, ggml_tensor* pos, int seq_len);

   private:
    PrefillConfig config_;
    BaseLMModel& base_;
    ResidualLMModel& residual_;
    FeatEncoderModel& feat_;
    ggml_tensor* embed_tokens_w_ = nullptr;  // [H, vocab] Q8_0（阶段⑩ Q4_K 实验未过验收，维持 Q8_0）
};

}  // namespace voxcpm

#endif  // VOXCPM_PREFILL_H
