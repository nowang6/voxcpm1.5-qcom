/**
 * @file feat-encoder.h
 * @brief VoxCPM Feature Encoder 单步 GGML 实现（阶段⑤）
 *
 * feat_encoder（VoxCPMLocEnc：in_proj + special_token + 4 层非因果 MiniCPM
 * encoder，无 KV cache / 无 mask）+ enc_to_lm_proj 一个整体。
 *
 * 与 model-export/feat/encoder.py::FeatureEncoderStep.forward_step 逐行对齐：
 *   curr_embed = enc_to_lm_proj(feat_encoder(pred_feat.unsqueeze(1)))[:, 0, :]
 *
 * - 输入 pred_feat ggml ne=[in_dim, P] F32（物理布局 = torch [P, D] 行主序；
 *   AR 单步 P=patch_size=2。与 DiT 输出 latent ne=[C, T] 的内存布局完全一致
 *   ——torch 侧 latent.transpose(1,2) 的"转置"在 ggml 列主序下就是同一段
 *   数据的重新解释，链上直传无需任何拷贝/转置节点）；
 * - in_proj(+bias) → patch 内最前拼 special_token（P → P+1）→ 4 层非因果
 *   GQA(16q/2kv, LongRoPE short_factor) + SwiGLU（pre-norm 残差，与 DiT
 *   decoder 同构，pos = 0..P，pos_tensor_ 静态 0..max_length-1）；
 * - 取 position 0（special token 位）= feat_hidden，再经 enc_to_lm_proj
 *   得 curr_embed —— ③④ 的单步输入。
 *
 * 权重（GGUF 原生类型常驻）：feat_encoder.* 2D 矩阵 Q8_0、norm/bias/
 * special_token F16、enc_to_lm_proj.weight Q8_0 / bias F16。配置读
 * voxcpm_enc_config_*（含 rope_theta / rope_short_factor 32 项）。
 */

#ifndef VOXCPM_FEAT_ENCODER_H
#define VOXCPM_FEAT_ENCODER_H

#include <memory>
#include <string>
#include <vector>

#include "voxcpm/common.h"
#include "voxcpm/context.h"

namespace voxcpm {

class VoxCPMBackend;
class VoxCPMWeightStore;

// =============================================================================
// 配置（从 GGUF 读取 voxcpm_enc_config_* 键）
// =============================================================================

struct FeatEncoderConfig {
    int in_dim = 64;  // voxcpm_enc_config_in_dim（= DiT in_channels）
    int hidden_size = 1024;
    int intermediate_size = 4096;
    int n_layer = 4;  // voxcpm_enc_config_num_hidden_layers
    int n_heads = 16;
    int n_kv_heads = 2;
    int head_dim = 64;
    int max_length = 64;  // RoPE pos 表维度（feat 序列恒短：P+1）
    float rms_norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    int rope_original_max = 64;            // ≤ 此长度用 short_factor；与 DiT 同款默认
    std::vector<float> rope_short_factor;  // 32 floats（head_dim/2）

    /** 从 GGUF 元数据加载；任何字段缺失都使用默认值 */
    void load_from_store(const VoxCPMWeightStore& store);
};

// =============================================================================
// 权重结构（指针非拥有；生命周期跟随 VoxCPMWeightStore）
// =============================================================================

struct FeatEncoderLayerWeights {
    ggml_tensor* input_layernorm = nullptr;           // [hidden_size]  F16
    ggml_tensor* q_proj = nullptr;                    // [hidden, nH*D]     Q8_0
    ggml_tensor* k_proj = nullptr;                    // [hidden, nKV*D]    Q8_0
    ggml_tensor* v_proj = nullptr;                    // [hidden, nKV*D]    Q8_0
    ggml_tensor* o_proj = nullptr;                    // [nH*D, hidden]     Q8_0
    ggml_tensor* post_attention_layernorm = nullptr;  // [hidden_size]  F16
    ggml_tensor* gate_proj = nullptr;                 // [hidden, inter]    Q8_0
    ggml_tensor* up_proj = nullptr;                   // [hidden, inter]    Q8_0
    ggml_tensor* down_proj = nullptr;                 // [inter, hidden]    Q8_0
};

struct FeatEncoderWeights {
    ggml_tensor* in_proj_weight = nullptr;        // [in_dim, hidden]   Q8_0
    ggml_tensor* in_proj_bias = nullptr;          // [hidden_size]      F16
    ggml_tensor* special_token = nullptr;         // [hidden,1,1,1]     F16（原样 4D）
    std::vector<FeatEncoderLayerWeights> layers;  // n_layer × DecoderLayer
    ggml_tensor* norm_weight = nullptr;           // encoder.norm [hidden] F16
    ggml_tensor* enc_to_lm_w = nullptr;           // [hidden, hidden]   Q8_0
    ggml_tensor* enc_to_lm_b = nullptr;           // [hidden_size]      F16
};

struct FeatEncoderOutputs {
    ggml_tensor* feat_hidden = nullptr;  // [hidden, 1] F32  CLS 位（= feat_out）；
                                         // B>1 时 [hidden, B]（每 batch 一列）
    ggml_tensor* curr_embed = nullptr;   // [hidden, 1] F32  = enc_to_lm_proj(·)；
                                         // B>1 时 [hidden, B]
};

// =============================================================================
// FeatEncoderModel - 单步前向（feat_encoder + enc_to_lm_proj）
// =============================================================================

class FeatEncoderModel {
   public:
    FeatEncoderModel();
    ~FeatEncoderModel();
    FeatEncoderModel(const FeatEncoderModel&) = delete;
    FeatEncoderModel& operator=(const FeatEncoderModel&) = delete;

    /**
     * @brief 从共享 VoxCPMWeightStore 加载 feat_encoder. / enc_to_lm_proj. 权重
     */
    bool load_from_store(const std::shared_ptr<VoxCPMWeightStore>& store);

    /**
     * @brief 构建派生张量：RoPE freq_factors + positions（幂等，首次调用有效）
     *
     * 无 KV cache（非因果全序列 attention），派生张量仅为 RoPE 服务，
     * 存独立持久 backend buffer（不进 gallocr 计算 arena）。
     */
    bool ensure_derived_weights(VoxCPMBackend& backend);

    /**
     * @brief 构建 prefill（B>1）专用影子权重集（阶段⑤' prefill QC，见 seq-qc.h）
     *
     * 读 VOXCPM_PREFILL_QC* 环境（off 默认 / cpu_q8）。成功派生后
     * forward_step 仅在 B>1（prefill 批量形态）时使用影子集；B==1（AR ⑤
     * 闭环）恒用 weights_ 原指针，零影响。幂等；off 时为 no-op。
     */
    bool ensure_seq_weights(VoxCPMBackend& backend);

    /**
     * @brief 释放 prefill（B>1）影子权重集并回退 weights_（prefill 完成后调用）
     *
     * prefill 之后编排层只走 B==1（AR ⑤ 闭环，恒用 weights_），seq 影子不再
     * 有任何读取方，立即归还可省数百 MB 常驻。幂等；未派生时 no-op。只释放
     * seq_*，不影响原权重路径。
     *
     * @return 释放的字节数，0 = 无影子可放
     */
    size_t release_seq_weights();

    /**
     * @brief 单步前向组图
     *
     * @param ctx       VoxCPMContext（图上下文，no_alloc=true）
     * @param pred_feat [in_dim, P] 或 [in_dim, P, B] F32（ggml_set_input 由
     *                  调用方标记）；AR 单步 P=2，物理布局 = torch pred_feat
     *                  [P, D] 行主序。B>1（M5 prompt-prefill：B=T 帧序列）时
     *                  special_token 按 batch 广播，输出列对应展开
     * @return feat_hidden / curr_embed 两个输出（ggml_set_output 由调用方标记）
     */
    FeatEncoderOutputs forward_step(VoxCPMContext& ctx, ggml_tensor* pred_feat) const;

    const FeatEncoderConfig& config() const {
        return config_;
    }

    ggml_context* derived_ctx() const {
        return derived_ctx_;
    }
    ggml_backend_buffer_t derived_buffer() const {
        return derived_buffer_;
    }

   private:
    ggml_tensor* rms_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight) const;
    ggml_tensor* linear_bias(ggml_context* ctx, ggml_tensor* w, ggml_tensor* b, ggml_tensor* x) const;
    ggml_tensor* swiglu_mlp(ggml_context* ctx, ggml_tensor* x, const FeatEncoderLayerWeights& lw) const;
    ggml_tensor* apply_rope(ggml_context* ctx, ggml_tensor* x, int seq_len) const;
    ggml_tensor* gqa_attention(ggml_context* ctx, ggml_tensor* x, int seq_len, const FeatEncoderLayerWeights& lw) const;
    ggml_tensor* decoder_layer(ggml_context* ctx, ggml_tensor* x, int seq_len, const FeatEncoderLayerWeights& lw) const;

    FeatEncoderConfig config_;
    FeatEncoderWeights weights_;

    // prefill（B>1）影子权重集（QC 派生，见 ensure_seq_weights；空 = 未启用）
    std::vector<FeatEncoderLayerWeights> seq_layers_;
    ggml_tensor* seq_in_proj_w_ = nullptr;
    ggml_tensor* seq_enc_to_lm_w_ = nullptr;
    ggml_context* seq_ctx_ = nullptr;
    ggml_backend_buffer_t seq_buffer_ = nullptr;

    // 派生张量（启动时构建一次）
    ggml_context* derived_ctx_ = nullptr;
    ggml_backend_buffer_t derived_buffer_ = nullptr;
    ggml_tensor* rope_freq_factors_ = nullptr;  // [head_dim/2] F32 = rope_short_factor
    ggml_tensor* pos_tensor_ = nullptr;         // [max_length] I32 = 0..max_length-1
    bool derived_ready_ = false;

    std::shared_ptr<VoxCPMWeightStore> store_;
};

}  // namespace voxcpm

#endif  // VOXCPM_FEAT_ENCODER_H
