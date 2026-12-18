/**
 * @file residual-lm.h
 * @brief VoxCPM Residual LM 单步解码 GGML 实现（阶段④）
 *
 * 一次自回归单步：residual_lm（6 层 MiniCPM decoder，GQA + LongRoPE + 静态
 * KV cache）→ mu 拼接（lm_to_dit_proj / res_to_dit_proj）。
 *
 * 与 model-export/lm/residual.py::ResidualLMStep.forward_step 逐行对齐：
 * - 输入 fsq_lm_hidden [B=1, hidden] F32 + input_embed [B=1, hidden] F32
 *   （ggml_set_input），residual_input = fsq_lm_hidden + input_embed；
 * - RoPE（post-rope 的 k 写 KV cache，torch 语义）后对 cache[0..position]
 *   做 GQA SDPA（单 token 无需 causal mask）；
 * - KV cache 静态定长 [D, max_length, nKV, B] F16，持久 backend buffer，
 *   图内经 ggml_cpy 写入槽位 view（sink 节点）；
 * - 输出 residual_hidden / mu 两个 F32 张量，mu 供阶段② UnifiedCFM。
 *
 * residual_lm 与 base_lm 同构（lm_config 深拷贝仅改 num_hidden_layers=6 /
 * vocab_size=0 → embed_tokens=Identity），图拓扑与 base-lm.cpp 逐节点一致。
 */

#ifndef VOXCPM_RESIDUAL_LM_H
#define VOXCPM_RESIDUAL_LM_H

#include <memory>
#include <string>
#include <vector>

#include "voxcpm/common.h"
#include "voxcpm/context.h"

namespace voxcpm {

class VoxCPMBackend;
class VoxCPMWeightStore;

// =============================================================================
// 配置（层数读 voxcpm_lm_config_residual_num_hidden_layers，其余与 BaseLM
// 共享 voxcpm_lm_config_* 键）
// =============================================================================

struct ResidualLMConfig {
    // 架构
    int hidden_size = 1024;
    int intermediate_size = 4096;
    int n_layer = 6;  // voxcpm_lm_config_residual_num_hidden_layers
    int n_heads = 16;
    int n_kv_heads = 2;
    int head_dim = 64;
    float rms_norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    int max_position_embeddings = 32768;
    int original_max_position_embeddings = 32768;
    int max_length = 4096;                 // KV cache 静态定长（setup_cache 口径）
    std::vector<float> rope_short_factor;  // 32 floats（head_dim/2）
    std::vector<float> rope_long_factor;   // == short（本 checkpoint）

    /** 从 GGUF 元数据加载；任何字段缺失都使用默认值 */
    void load_from_store(const VoxCPMWeightStore& store);

    /** 是否使用 short_factor（seq ≤ original_max 恒 true，scaling=1.0） */
    bool use_short_factor() const {
        return max_position_embeddings <= original_max_position_embeddings;
    }
};

// =============================================================================
// 权重结构（指针非拥有；生命周期跟随 VoxCPMWeightStore）
// =============================================================================

struct ResidualLMLayerWeights {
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

struct ResidualLMHeadWeights {
    // mu 拼接（voxcpm.py L857-859：作用在 fsq 后的 lm_hidden 与 residual_hidden）
    ggml_tensor* lm_to_dit_w = nullptr;   // [hidden, hidden]  Q8_0
    ggml_tensor* lm_to_dit_b = nullptr;   // [hidden]          F16
    ggml_tensor* res_to_dit_w = nullptr;  // [hidden, hidden]  Q8_0
    ggml_tensor* res_to_dit_b = nullptr;  // [hidden]          F16
};

struct ResidualLMOutputs {
    ggml_tensor* residual_hidden = nullptr;  // [hidden, 1] F32
    ggml_tensor* mu = nullptr;               // [hidden, 1] F32
    // KV cache 写入节点（ggml_cpy 的 dst = 槽位 view），本图内无下游读取，
    // 必须作为 sink expand 进图，否则下一步读不到本步写入
    std::vector<ggml_tensor*> sinks;
};

// =============================================================================
// ResidualLMModel - 单步解码（residual_lm + mu 拼接）
// =============================================================================

class ResidualLMModel {
   public:
    ResidualLMModel();
    ~ResidualLMModel();
    ResidualLMModel(const ResidualLMModel&) = delete;
    ResidualLMModel& operator=(const ResidualLMModel&) = delete;

    /**
     * @brief 从共享 VoxCPMWeightStore 加载 residual_lm. / lm_to_dit_proj. /
     *        res_to_dit_proj. 权重
     */
    bool load_from_store(const std::shared_ptr<VoxCPMWeightStore>& store);

    /**
     * @brief KV cache 容量运行时收缩（编排层按本次合成需求自动收缩）
     *
     * 只许压小不许放大；单源覆盖即可（本模型图内步长直接消费 max_length）。
     * 与 VOXCPM_KV_MAX_LEN 同语义（env 人工覆盖 load 时先行，二者取更小）。
     * 必须在 ensure_derived_weights 之前调用（派生张量分配后 no-op）。
     */
    void set_kv_capacity(int v);

    /**
     * @brief 构建派生张量：RoPE freq_factors + positions + 2*n_layer 个 KV cache
     *        张量（DEQ_F32 模式下再 + 每个 Q8_0 权重一个 F32 反量化副本）
     *
     * KV cache 分配在独立持久 backend buffer（绝不进 gallocr 计算 arena，
     * 下一步 alloc_graph 会复用 arena 内存）。幂等；首次调用有效。
     */
    bool ensure_derived_weights(VoxCPMBackend& backend);

    /**
     * @brief 构建 forward_seq 专用影子权重集（阶段⑤' prefill QC，见 seq-qc.h）
     *
     * 读 VOXCPM_PREFILL_QC* 环境（off 默认 / cpu_q8）。成功派生后
     * forward_seq 自动使用影子集；forward_step（AR 单步 decode）恒用
     * layers_ 原指针，零影响。幂等；off 时为 no-op。
     */
    bool ensure_seq_weights(VoxCPMBackend& backend);

    /**
     * @brief 释放 forward_seq 影子权重集并回退 layers_（prefill 完成后调用）
     *
     * prefill 之后编排层只走 forward_step / forward_mu（恒用 layers_ /
     * step 影子），seq 影子不再有任何读取方，立即归还可省数百 MB 常驻。
     * 幂等；未派生时 no-op。
     *
     * @return 释放的字节数，0 = 无影子可放
     */
    size_t release_seq_weights();

    /**
     * @brief 构建 forward_step / forward_mu 专用影子权重集（LM decode QC，
     *        见 seq-qc.h lm_qc_spec_from_env）
     *
     * 读 VOXCPM_LM_QC* 环境（缺省 cpu_q4 启用 / cpu_q8 / off 关闭）。成功派生后
     * forward_step / forward_mu 自动使用影子集（含 lm_to_dit/res_to_dit 两个
     * mu 投影）；forward_seq（prefill）不受影响。幂等；off 时为 no-op。
     * 影子集与 Q8_0 原权重并存，增约 60 MB（Q4_0）常驻内存。
     */
    bool ensure_step_weights(VoxCPMBackend& backend);

    /**
     * @brief 单步前向组图（position 无关静态拓扑，可循环外一次构建循环内复用）
     *
     * @param ctx            VoxCPMContext（图上下文，no_alloc=true）
     * @param fsq_lm_hidden  [hidden, 1] F32（ggml_set_input，阶段③ fsq 输出）
     * @param input_embed    [hidden, 1] F32（ggml_set_input，curr_embed_step）
     * @param n_kv_max       attention 前缀长度（构图期常量，≥ 本图触达的最大
     *                       绝对位置 + 1；与 base_lm 同款约束）
     * @return 两个输出 + KV 写入 sink（sinks 需由调用方 build_forward_expand）
     *
     * flash mask 取 attn_mask_tensor_ 的 [n_kv_max, 1] 前缀 view（持久
     * derived buffer 存储，原因同 base_lm——图 ctx 输入会被共享 gallocr
     * arena 里其他图的中间量覆盖）。槽位 i ≤ 当前绝对位置 → 0，否则 -inf；
     * 调用方每步 tensor_set。
     *
     * 调用方须在 compute 前把绝对位置灌入 pos_tensor_（backend.tensor_set）；
     * KV cache 未写槽位语义依赖 cache 已 memset 0 初始化（掩码槽位 0×V 累加）。
     */
    ResidualLMOutputs forward_step(VoxCPMContext& ctx, ggml_tensor* fsq_lm_hidden, ggml_tensor* input_embed,
                                   int n_kv_max) const;

    /**
     * @brief 仅 mu 拼接小图（M4 链每帧在 ③④ 单步之前计算）
     *
     * mu = lm_to_dit_proj(fsq_lm_hidden) + res_to_dit_proj(residual_hidden)
     * （voxcpm.py L857-859，作用在上一帧的 fsq 后 lm_hidden 与 residual_hidden）
     *
     * @param ctx             VoxCPMContext（图上下文，no_alloc=true）
     * @param fsq_lm_hidden   [hidden, 1] F32（ggml_set_input 由调用方标记）
     * @param residual_hidden [hidden, 1] F32（ggml_set_input 由调用方标记）
     * @return mu [hidden, 1] F32（ggml_set_output 由调用方标记）
     */
    ggml_tensor* forward_mu(VoxCPMContext& ctx, ggml_tensor* fsq_lm_hidden, ggml_tensor* residual_hidden) const;

    /**
     * @brief 全序列因果前向组图（阶段⑤' Prompt Prefill，T>1）
     *
     * 与 base_lm 的 forward_seq 同构（6 层，末层 rms_norm 收尾，无 mu 拼接 ——
     * mu 由调用方按需对末位 hidden 另行计算）。KV cache 写入槽位
     * [n_past, n_past+T)。
     *
     * @param ctx         VoxCPMContext（图上下文，no_alloc=true）
     * @param x           [hidden, T] F32（ggml_set_input 由调用方标记）
     * @param causal_mask [T, T] F16
     * @param seq_len     T（1 < T ≤ max_length）
     * @param n_past      历史 KV 长度（本期恒 0；分块 prefill 留作后续优化）
     * @param sinks       KV 写入节点追加（调用方须 build_forward_expand）
     * @return residual_raw [hidden, T] F32（末层 norm 后）
     */
    ggml_tensor* forward_seq(VoxCPMContext& ctx, ggml_tensor* x, ggml_tensor* causal_mask, int seq_len, int n_past,
                             std::vector<ggml_tensor*>& sinks) const;

    const ResidualLMConfig& config() const {
        return config_;
    }

    /** @brief KV cache K 张量 [D, max_length, nKV, 1] F16（层 i） */
    ggml_tensor* kv_k(int layer) const {
        return kv_k_[layer];
    }
    /** @brief KV cache V 张量 [D, max_length, nKV, 1] F16（层 i） */
    ggml_tensor* kv_v(int layer) const {
        return kv_v_[layer];
    }
    /** @brief persistent positions 张量 [1] I32（每步 tensor_set 绝对位置） */
    ggml_tensor* pos_tensor() const {
        return pos_tensor_;
    }
    /** @brief persistent positions 表 [max_length] I32 = 0..L-1（全序列 RoPE 取前缀 view） */
    ggml_tensor* pos_seq_tensor() const {
        return pos_seq_tensor_;
    }
    /**
     * @brief 单步 flash mask 持久张量 [max_length, 1] F16（derived buffer 存储）
     *
     * forward_step 取其 [n_kv_max, 1] 前缀 view 进图；调用方每步
     * tensor_set 前 n_kv_max 个槽位。持久化原因同 base_lm（图 ctx 输入
     * 会被共享 gallocr arena 里其他图的中间量覆写）。
     */
    ggml_tensor* attn_mask_tensor() const {
        return attn_mask_tensor_;
    }

    ggml_context* derived_ctx() const {
        return derived_ctx_;
    }
    ggml_backend_buffer_t derived_buffer() const {
        return derived_buffer_;
    }

   private:
    ggml_tensor* rms_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w) const;
    ggml_tensor* linear_bias(ggml_context* ctx, ggml_tensor* w, ggml_tensor* b, ggml_tensor* x) const;
    ggml_tensor* swiglu_mlp(ggml_context* ctx, ggml_tensor* x, const ResidualLMLayerWeights& lw) const;
    ggml_tensor* apply_rope(ggml_context* ctx, ggml_tensor* x) const;
    ggml_tensor* apply_rope_seq(ggml_context* ctx, ggml_tensor* x, int seq_len, int n_past) const;
    ggml_tensor* attention_step(ggml_context* ctx, ggml_tensor* x, int n_kv_max, ggml_tensor* mask,
                                const ResidualLMLayerWeights& lw, int layer, std::vector<ggml_tensor*>& sinks) const;
    ggml_tensor* attention_seq(ggml_context* ctx, ggml_tensor* x, ggml_tensor* causal_mask, int seq_len, int n_past,
                               const ResidualLMLayerWeights& lw, int layer, std::vector<ggml_tensor*>& sinks) const;
    ggml_tensor* decoder_layer(ggml_context* ctx, ggml_tensor* x, int n_kv_max, ggml_tensor* mask,
                               const ResidualLMLayerWeights& lw, int layer, std::vector<ggml_tensor*>& sinks) const;
    ggml_tensor* decoder_layer_seq(ggml_context* ctx, ggml_tensor* x, ggml_tensor* causal_mask, int seq_len, int n_past,
                                   const ResidualLMLayerWeights& lw, int layer, std::vector<ggml_tensor*>& sinks) const;

    ResidualLMConfig config_;
    std::vector<ResidualLMLayerWeights> layers_;
    ResidualLMHeadWeights head_;
    ggml_tensor* norm_weight_ = nullptr;  // residual_lm.norm.weight [hidden] F16

    // forward_seq 影子权重集（QC 派生，见 ensure_seq_weights；空 = 未启用）
    std::vector<ResidualLMLayerWeights> seq_layers_;
    // forward_step / forward_mu 影子权重集（LM decode QC；空 = 未启用）
    std::vector<ResidualLMLayerWeights> step_layers_;
    ResidualLMHeadWeights step_head_;
    ggml_context* step_ctx_ = nullptr;
    ggml_backend_buffer_t step_buffer_ = nullptr;
    ggml_context* seq_ctx_ = nullptr;
    ggml_backend_buffer_t seq_buffer_ = nullptr;

    // 派生张量（启动时构建一次）
    ggml_context* derived_ctx_ = nullptr;
    ggml_backend_buffer_t derived_buffer_ = nullptr;
    ggml_tensor* rope_freq_factors_ = nullptr;  // [head_dim/2] F32 = rope_short_factor
    ggml_tensor* pos_tensor_ = nullptr;         // [1] I32 当前绝对位置（单步）
    ggml_tensor* pos_seq_tensor_ = nullptr;     // [max_length] I32 = 0..L-1（全序列）
    ggml_tensor* attn_mask_tensor_ = nullptr;   // [L, 1] F16 单步 flash mask（derived buffer）
    std::vector<ggml_tensor*> kv_k_;            // n_layer × [D, max_length, nKV, 1] F16
    std::vector<ggml_tensor*> kv_v_;
    bool derived_ready_ = false;
    bool deq_f32_ = false;  // VOXCPM_RESLM_DEQ_F32：Q8_0→F32 反量化校验模式

    std::shared_ptr<VoxCPMWeightStore> store_;
};

}  // namespace voxcpm

#endif  // VOXCPM_RESIDUAL_LM_H
