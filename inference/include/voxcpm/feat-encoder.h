/**
 * @file feat-encoder.h
 * @brief VoxCPM1.5 FeatEncoder 将每个 patch 编码为一个 LM 输入向量。
 *
 * AR 单步输入 ne=[64, 4]，与 DiT 输出内存布局一致，无需转置。
 * in_proj 后在每个 patch 前加入 special_token，8 层非因果 MiniCPM
 * 在 patch 内做全注意力，无需 KV cache。取位置 0 的隐藏状态，
 * 经 enc_to_lm_proj 得到 curr_embed。权重精度由 GGUF 决定。
 */

#ifndef VOXCPM_FEAT_ENCODER_H
#define VOXCPM_FEAT_ENCODER_H

#include <memory>
#include <string>
#include <vector>

#include "voxcpm/common.h"
#include "voxcpm/context.h"

namespace voxcpm {
struct FeatMatmul;

class VoxCPMBackend;
class VoxCPMWeightStore;

// =============================================================================
// 配置（从 GGUF 读取 voxcpm_enc_config_* 键）
// =============================================================================

struct FeatEncoderConfig {
    int in_dim = 64;  // voxcpm_enc_config_in_dim（= DiT in_channels）
    int hidden_size = 1024;
    int intermediate_size = 4096;
    int n_layer = 8;  // voxcpm_enc_config_num_hidden_layers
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
     * forward_step 仅在显式 sequence=true 时使用序列影子。
     */
    bool ensure_seq_weights(VoxCPMBackend& backend);

    /**
     * @brief 释放 prefill（B>1）影子权重集并回退 weights_（prefill 完成后调用）
     *
     * prefill 之后编排层只走 B==1（AR ⑤ 闭环，恒用 weights_），seq 影子不再
     * 有任何读取方，可释放其持久缓冲区。幂等；未派生时 no-op。只释放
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
     *                  调用方标记）；AR 单步 P=4，物理布局 = torch pred_feat
     *                  [P, D] 行主序。B>1（prompt-prefill：B=T 帧序列）时
     *                  special_token 按 batch 广播，输出列对应展开
     * @return feat_hidden / curr_embed 两个输出（ggml_set_output 由调用方标记）
     */
    FeatEncoderOutputs forward_step(VoxCPMContext& ctx, ggml_tensor* pred_feat, bool sequence = false,
                                    int original_length = 0) const;

    bool suffix_matches(int full_columns, int suffix_columns) const;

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
    ggml_tensor* swiglu_mlp(ggml_context* ctx, ggml_tensor* x, const FeatEncoderLayerWeights& lw,
                            FeatMatmul& mat) const;
    ggml_tensor* apply_rope(ggml_context* ctx, ggml_tensor* x, int seq_len) const;
    ggml_tensor* gqa_attention(ggml_context* ctx, ggml_tensor* x, int seq_len, const FeatEncoderLayerWeights& lw,
                               FeatMatmul& mat) const;
    ggml_tensor* decoder_layer(ggml_context* ctx, ggml_tensor* x, int seq_len, const FeatEncoderLayerWeights& lw,
                               FeatMatmul& mat) const;

    FeatEncoderConfig config_;
    FeatEncoderWeights weights_;

    // prefill（B>1）影子权重集（QC 派生，见 ensure_seq_weights；空 = 未启用）
    std::vector<FeatEncoderLayerWeights> seq_layers_;
    ggml_tensor* seq_in_proj_w_ = nullptr;
    ggml_tensor* seq_enc_to_lm_w_ = nullptr;
    int seq_threads_ = 0;
    bool repack_only_ = false;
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
