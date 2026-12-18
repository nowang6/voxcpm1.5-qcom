/**
 * @file base-lm.h
 * @brief VoxCPM Base LM 单步解码 GGML 实现（阶段③）
 *
 * 一次自回归单步：base_lm（24 层 MiniCPM decoder，GQA + LongRoPE + 静态 KV
 * cache）→ fsq_layer（真实标量量化）→ stop_proj/SiLU/stop_head。
 *
 * 从 ~/code/llama.cpp 迁移的 MiniCPM4 实现接入（见 src/models/）：模型结构
 * （hparams/权重表）由 llama_model_minicpm（LLM_ARCH_MINICPM）装载，decoder
 * 前向图由 llama_model_granite（upstream granite graph 的 slim 移植）构建，
 * 本类保留为 facade：持有 llama_model、派生张量（KV cache/positions/rope
 * 因子）、QC 影子权重集，并在末层 norm 后拼 FSQ/stop 尾巴（TTS 专有，无
 * lm_head）。
 *
 * 与 model-export/lm/lm.py::BaseLMStep.forward_step 逐行对齐：
 * - 输入 input_embed [B=1, hidden] F32 + position（构图期常量）；
 * - RoPE（post-rope 的 k 写 KV cache，torch 语义）后对 cache[0..position]
 *   做 GQA SDPA（单 token 无需 causal mask）；
 * - KV cache 静态定长 [D, max_length, nKV, B] F16，持久 backend buffer，
 *   图内经 ggml_cpy 写入槽位 view（sink 节点）；
 * - 输出 raw_hidden / fsq_hidden / stop_logits 三个 F32 张量。
 *
 * 注意：embed_tokens / lm_head / tokenizer 不在本阶段范围（README 阶段⑤'）。
 */

#ifndef VOXCPM_BASE_LM_H
#define VOXCPM_BASE_LM_H

// #include "voxcpm/common.h"
#include <memory>
#include <vector>

#include "voxcpm/context.h"

struct ggml_backend_buffer;

namespace voxcpm {

class VoxCPMBackend;
class VoxCPMWeightStore;
class llama_model_minicpm;

// =============================================================================
// 配置（从 GGUF 读取 voxcpm_lm_config_* 键）
// =============================================================================

struct BaseLMConfig {
    // 架构
    int hidden_size = 1024;
    int intermediate_size = 4096;
    int n_layer = 24;
    int n_heads = 16;
    int n_kv_heads = 2;
    int head_dim = 64;
    float rms_norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    int max_position_embeddings = 32768;
    int original_max_position_embeddings = 32768;
    int max_length = 2048;  // KV cache 静态定长（setup_cache 口径）
    int fsq_latent_dim = 256;
    int fsq_scale = 9;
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

struct BaseLMHeadWeights {
    // fsq_layer（ScalarQuantizationLayer）：真实量化 round(tanh(x)*scale)/scale
    ggml_tensor* fsq_in_w = nullptr;   // [hidden, latent]  Q8_0
    ggml_tensor* fsq_in_b = nullptr;   // [latent]          F16
    ggml_tensor* fsq_out_w = nullptr;  // [latent, hidden]  Q8_0
    ggml_tensor* fsq_out_b = nullptr;  // [hidden]          F16
    // stop 判定（作用在 fsq_hidden 上）
    ggml_tensor* stop_proj_w = nullptr;  // [hidden, hidden]  F16
    ggml_tensor* stop_proj_b = nullptr;  // [hidden]          F16
    ggml_tensor* stop_head_w = nullptr;  // [hidden, 2]       F16（无 bias）
};

struct BaseLMOutputs {
    ggml_tensor* raw_hidden = nullptr;   // [hidden, 1] F32
    ggml_tensor* fsq_hidden = nullptr;   // [hidden, 1] F32
    ggml_tensor* stop_logits = nullptr;  // [2, 1]      F32
    // KV cache 写入节点（ggml_cpy 的 dst = 槽位 view），本图内无下游读取，
    // 必须作为 sink expand 进图，否则下一步读不到本步写入
    std::vector<ggml_tensor*> sinks;
};

// =============================================================================
// BaseLMModel - 单步解码（base_lm + fsq_layer + stop 头）
// =============================================================================

class BaseLMModel {
   public:
    BaseLMModel();
    ~BaseLMModel();
    BaseLMModel(const BaseLMModel&) = delete;
    BaseLMModel& operator=(const BaseLMModel&) = delete;

    /**
     * @brief 从共享 VoxCPMWeightStore 加载 base_lm. / fsq_layer. / stop_* 权重
     *
     * base_lm.* 经 llama_model_minicpm（LLM_ARCH_MINICPM）装载：通用
     * hparams（层数/维度/rope）+ arch 专有（rms_eps/mup 缩放）+ 各层权重表
     * （LLM_TN unified GGUF 命名）。
     */
    bool load_from_store(const std::shared_ptr<VoxCPMWeightStore>& store);

    /**
     * @brief KV cache 容量运行时收缩（编排层按本次合成需求自动收缩）
     *
     * 只许压小不许放大；config_.max_length 与 hparams.n_ctx 双源同覆盖
     * （与 VOXCPM_KV_MAX_LEN 同语义，env 人工覆盖 load 时先行，二者取更小）。
     * 必须在 ensure_derived_weights 之前调用——KV cache/pos/mask 等派生张量
     * 按容量一次性分配到持久 buffer，分配（derived_ready_）后本调用 no-op。
     */
    void set_kv_capacity(int v);

    /**
     * @brief 构建派生张量：RoPE freq_factors + positions + 48 个 KV cache 张量
     *
     * KV cache 分配在独立持久 backend buffer（绝不进 gallocr 计算 arena，
     * 下一步 alloc_graph 会复用 arena 内存）。rope 因子派生张量建好后回填
     * model.layers[i].rope_long/rope_short（upstream 是 GGUF 张量，本项目
     * 是 KV 数组）。幂等；首次调用有效。
     */
    bool ensure_derived_weights(VoxCPMBackend& backend);

    /**
     * @brief 构建 forward_seq 专用影子模型（阶段⑤' prefill QC，见 seq-qc.h）
     *
     * 读 VOXCPM_PREFILL_QC* 环境（off 默认 / cpu_q8）。成功派生后
     * forward_seq 自动使用影子模型（I8MM repack GEMM）；forward_step
     * （AR 单步 decode）恒用主模型，零影响。幂等；off 时为 no-op。
     */
    bool ensure_seq_weights(VoxCPMBackend& backend);

    /**
     * @brief 释放 forward_seq 影子模型并回退主模型（prefill 完成后调用）
     *
     * prefill 之后编排层只走 forward_step（恒用主模型 / step 影子），seq
     * 影子不再有任何读取方，立即归还可省数百 MB 常驻。幂等；未派生时
     * no-op。释放后 ensure_seq_weights 可再次派生（tts 流程无此路径）。
     *
     * @return 释放的字节数，0 = 无影子可放
     */
    size_t release_seq_weights();

    /**
     * @brief 构建 forward_step 专用影子模型（LM decode QC，见 seq-qc.h
     *        lm_qc_spec_from_env）
     *
     * 读 VOXCPM_LM_QC* 环境（缺省 cpu_q4 启用 / cpu_q8 / off 关闭）。成功派生后
     * forward_step 自动使用影子模型（Q4_0/Q8_0 repack I8MM GEMM，decode
     * GEMV 权重字节流减半 → 冷缓存校准 1.5-1.8×，GONOGO §2.4 GO）；
     * forward_seq（prefill）不受影响。幂等；off 时为 no-op。注意：影子集
     * 与 Q8_0 原权重并存，base+res 增加约 220 MB（Q4_0）常驻内存。
     */
    bool ensure_step_weights(VoxCPMBackend& backend);

    /**
     * @brief 单步前向组图（position 无关静态拓扑，可循环外一次构建循环内复用）
     *
     * @param ctx         VoxCPMContext（图上下文，no_alloc=true）
     * @param input_embed [hidden, 1] F32（ggml_set_input）
     * @param n_kv_max    attention 前缀长度（构图期常量，≥ 本图触达的最大绝对
     *                    位置 + 1；一般 = prefill 长度 + AR 帧数上限）
     * @return 三个输出 + KV 写入 sink（sinks 需由调用方 build_forward_expand）
     *
     * flash mask 取 attn_mask_tensor_ 的 [n_kv_max, 1] 前缀 view——持久
     * derived buffer 存储（若放调用方图 ctx，会被共享 gallocr arena 里其他图
     * 的中间量覆盖，见 tts.cpp §⑦ 纪律注释）。槽位 i ≤ 当前绝对位置 → 0，
     * 否则 -inf；调用方每步 tensor_set（每步把新写入槽位置 0 即可）。
     *
     * 调用方须在 compute 前把绝对位置灌入 pos_tensor_（backend.tensor_set）；
     * KV cache 未写槽位语义依赖 cache 已 memset 0 初始化（掩码槽位 0×V 累加）。
     */
    BaseLMOutputs forward_step(VoxCPMContext& ctx, ggml_tensor* input_embed, int n_kv_max) const;

    /**
     * @brief 仅 FSQ 量化图（M4 链种子：lm_hidden_0 = fsq(enc_last)）
     *
     * @param ctx        VoxCPMContext（图上下文，no_alloc=true）
     * @param raw_hidden [hidden, 1] F32（ggml_set_input 由调用方标记）
     * @return fsq_hidden [hidden, 1] F32（ggml_set_output 由调用方标记）
     */
    ggml_tensor* forward_fsq(VoxCPMContext& ctx, ggml_tensor* raw_hidden) const;

    /**
     * @brief 全序列因果前向组图（阶段⑤' Prompt Prefill，T>1）
     *
     * 与 model-export/lm/minicpm.py::MiniCPMModel.forward（is_causal=True）
     * 逐行对齐：position = arange(T)（RoPE 多位置），全序列因果 mask（F16
     * [T,T]，调用方经 PrefillModel::build_causal_mask 构造），每层把含 RoPE
     * 的 K/V 批量写入 KV cache 槽位 [n_past, n_past+T)，末层 rms_norm 收尾。
     *
     * @param ctx         VoxCPMContext（图上下文，no_alloc=true）
     * @param x           [hidden, T] F32（ggml_set_input 由调用方标记）
     * @param causal_mask [T, T] F16（闪存注意力 mask：key 对 query 的可见性）
     * @param seq_len     T（1 < T ≤ max_length）
     * @param n_past      历史 KV 长度（本期恒 0；分块 prefill 留作后续优化）
     * @param sinks       KV 写入节点追加（调用方须 build_forward_expand）
     * @return enc_raw [hidden, T] F32（末层 norm 后）
     */
    ggml_tensor* forward_seq(VoxCPMContext& ctx, ggml_tensor* x, ggml_tensor* causal_mask, int seq_len, int n_past,
                             std::vector<ggml_tensor*>& sinks) const;

    const BaseLMConfig& config() const {
        return config_;
    }
    const BaseLMHeadWeights& head_weights() const {
        return head_;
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
     * tensor_set 前 n_kv_max 个槽位（i ≤ 当前绝对位置 → 0，否则 -inf）。
     * 持久化原因：图 ctx 输入张量会被共享 gallocr arena 里其他图的中间量
     * 覆写（data==NULL 时按 arena 分配），mask 必须与 pos_tensor_ 同款
     * 派生缓冲生命周期。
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
    // FSQ/stop 尾巴（TTS 专有；decoder 主体在 llama-graph）
    ggml_tensor* linear_bias(ggml_context* ctx, ggml_tensor* w, ggml_tensor* b, ggml_tensor* x) const;
    ggml_tensor* apply_fsq(ggml_context* ctx, ggml_tensor* raw_hidden) const;

    // 影子模型派生公共体：整表拷贝主模型（norm 等 F16 1D 共享），2D 矩阵
    // 槽位由 derive_seq_q8_0_shadow/derive_seq_q4_0_shadow 回写
    bool derive_shadow_model(bool for_step, VoxCPMBackend& backend);

    BaseLMConfig config_;
    BaseLMHeadWeights head_;

    // llama.cpp 风格模型（主 + 两个 QC 影子；空 = 未派生，回退主模型）
    std::unique_ptr<llama_model_minicpm> model_;
    std::unique_ptr<llama_model_minicpm> seq_model_;
    std::unique_ptr<llama_model_minicpm> step_model_;

    // QC 影子派生产物（seq-qc 派生的持久 ctx/buffer，nullptr = 未启用）
    ggml_context* seq_ctx_ = nullptr;
    ggml_backend_buffer_t seq_buffer_ = nullptr;
    ggml_context* step_ctx_ = nullptr;
    ggml_backend_buffer_t step_buffer_ = nullptr;

    // 派生张量（启动时构建一次）
    ggml_context* derived_ctx_ = nullptr;
    ggml_backend_buffer_t derived_buffer_ = nullptr;
    ggml_tensor* rope_freq_factors_ = nullptr;  // [head_dim/2] F32 = rope_short_factor
    ggml_tensor* rope_long_factors_ = nullptr;  // [head_dim/2] F32 = rope_long_factor
    ggml_tensor* pos_tensor_ = nullptr;         // [1] I32 当前绝对位置（单步）
    ggml_tensor* attn_mask_tensor_ = nullptr;   // [L, 1] F16 单步 flash mask（derived buffer）
    ggml_tensor* pos_seq_tensor_ = nullptr;     // [max_length] I32 = 0..L-1（全序列）
    std::vector<ggml_tensor*> kv_k_;            // n_layer × [D, max_length, nKV, 1] F16
    std::vector<ggml_tensor*> kv_v_;
    float fsq_scale_f_ = 9.0f;  // map_custom1 userdata（load_from_store 时从配置同步）
    bool derived_ready_ = false;
    bool deq_f32_ = false;  // VOXCPM_BASELM_DEQ_F32：Q8_0→F32 反量化校验模式

    std::shared_ptr<VoxCPMWeightStore> store_;
};

}  // namespace voxcpm

#endif  // VOXCPM_BASE_LM_H
