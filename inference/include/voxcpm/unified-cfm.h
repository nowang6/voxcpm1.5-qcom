/**
 * @file unified-cfm.h
 * @brief VoxCPM Unified Conditional Flow Matching (DiT) implementation
 *
 * DiT 单步速度场估计器 (VoxCPMLocDiT) + 多步 ODE Euler 求解器 (UnifiedCFM)。
 *
 * - GGUF 张量命名约定 dit.*（而非 locdit.*）
 * - VoxCPMContext / VoxCPMBackend / VoxCPMWeightStore API
 * - 无 MiniCPM 子图缓存 / 无 KV cache（DiT 序列短，简化）
 * - 无 CFG pair mask trick；CFG 直接沿 batch 维拼接
 */

#ifndef VOXCPM_UNIFIED_CFM_H
#define VOXCPM_UNIFIED_CFM_H

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "voxcpm/common.h"
#include "voxcpm/context.h"

namespace voxcpm {

class VoxCPMBackend;
class VoxCPMWeightStore;

// =============================================================================
// 配置（从 GGUF 读取 voxcpm_dit_config_* 键）
// =============================================================================

struct UnifiedCFMConfig {
    // 架构
    int hidden_size = 1024;
    int intermediate_size = 4096;
    int n_heads = 16;
    int n_kv_heads = 2;
    int n_layer = 8;  // GGUF 覆盖
    int head_dim = 64;
    int in_channels = 64;  // = feat_dim（与 dit.in_proj.weight->ne[0] 一致）
    int patch_size = 4;    // GGUF 覆盖；每步序列 = 1 + patch(cond) + patch(x)
    int out_channels = 64;
    int max_length = 64;  // RoPE 表维度（DiT 实际 seq = 1 + 2·patch_size = 9）
    float rms_norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    int rope_original_max = 64;            // ≤ 此长度用 short_factor；> 此长度才用 long_factor（键未导出，沿用默认）
    std::vector<float> rope_short_factor;  // 32 floats（head_dim/2）
    std::vector<float> rope_long_factor;   // 32 floats（备用；DiT 不会用到）

    // ODE / 采样
    int n_timesteps = 10;
    float cfg_value = 2.0f;
    float temperature = 1.0f;
    float sway_sampling_coef = 1.0f;
    bool use_cfg_zero_star = true;
    // CFG 蒸馏：true 时 cfg_mlp（w 嵌入）就位，求解走单前向路径（CFG 烘焙进
    // 权重，无 2B 双分支/CFG-Zero*/零初始化步；cfg_value 即训练 w，须为 2.0）
    bool use_distill = false;

    /** 从 GGUF 元数据加载；任何字段缺失都使用默认值 */
    void load_from_store(const VoxCPMWeightStore& store);

    /** 是否使用 short_factor（DiT 始终 true） */
    bool use_short_factor() const {
        return max_length <= rope_original_max;
    }
};

// =============================================================================
// 权重结构（指针非拥有；生命周期跟随 VoxCPMWeightStore）
// =============================================================================

struct LocDiTLayerWeights {
    ggml_tensor* input_layernorm = nullptr;           // [hidden_size]  F16
    ggml_tensor* q_proj = nullptr;                    // [hidden_size, n_heads * head_dim]        Q4_0
    ggml_tensor* k_proj = nullptr;                    // [hidden_size, n_kv_heads * head_dim]    Q4_0
    ggml_tensor* v_proj = nullptr;                    // [hidden_size, n_kv_heads * head_dim]    Q4_0
    ggml_tensor* o_proj = nullptr;                    // [n_heads * head_dim, hidden_size]       Q4_0
    ggml_tensor* post_attention_layernorm = nullptr;  // [hidden_size]  F16
    ggml_tensor* gate_proj = nullptr;                 // [hidden_size, intermediate_size]        Q4_0
    ggml_tensor* up_proj = nullptr;                   // [hidden_size, intermediate_size]        Q4_0
    ggml_tensor* down_proj = nullptr;                 // [intermediate_size, hidden_size]        Q4_0
};

struct LocDiTWeights {
    // in / cond / out projections
    ggml_tensor* in_proj_weight = nullptr;    // [in_channels, hidden_size]  Q4_0
    ggml_tensor* in_proj_bias = nullptr;      // [hidden_size]  F16
    ggml_tensor* cond_proj_weight = nullptr;  // [in_channels, hidden_size]  Q4_0
    ggml_tensor* cond_proj_bias = nullptr;    // [hidden_size]  F16
    ggml_tensor* out_proj_weight = nullptr;   // [hidden_size, out_channels] Q4_0
    ggml_tensor* out_proj_bias = nullptr;     // [out_channels]  F16

    // timestep MLP (sinusoidal -> Linear -> SiLU -> Linear)
    ggml_tensor* time_mlp_l1_weight = nullptr;
    ggml_tensor* time_mlp_l1_bias = nullptr;
    ggml_tensor* time_mlp_l2_weight = nullptr;
    ggml_tensor* time_mlp_l2_bias = nullptr;
    ggml_tensor* dt_mlp_l1_weight = nullptr;
    ggml_tensor* dt_mlp_l1_bias = nullptr;
    ggml_tensor* dt_mlp_l2_weight = nullptr;
    ggml_tensor* dt_mlp_l2_bias = nullptr;

    // CFG 蒸馏 w 嵌入（仅蒸馏 GGUF 存在；与 time_mlp 同构同精度 F16）
    ggml_tensor* cfg_mlp_l1_weight = nullptr;
    ggml_tensor* cfg_mlp_l1_bias = nullptr;
    ggml_tensor* cfg_mlp_l2_weight = nullptr;
    ggml_tensor* cfg_mlp_l2_bias = nullptr;

    std::vector<LocDiTLayerWeights> layers;  // size = n_layer
    ggml_tensor* norm_weight = nullptr;      // [hidden_size]  F16
};

// =============================================================================
// LocDiTModel - 单步速度场估计器（VoxCPMLocDiT）
// =============================================================================

// 单次 ODE 构图内共享不变的条件节点；只存图节点，不跨图/请求缓存结果。
struct LocDiTCondition {
    ggml_tensor* projection = nullptr;
    ggml_tensor* dt_embedding = nullptr;
    ggml_tensor* cfg_embedding = nullptr;
};

class LocDiTModel {
   public:
    LocDiTModel();
    ~LocDiTModel();
    LocDiTModel(const LocDiTModel&) = delete;
    LocDiTModel& operator=(const LocDiTModel&) = delete;

    /**
     * @brief 从共享 VoxCPMWeightStore 加载 dit.* 权重和配置（官方 87 个张量，蒸馏 91 个）
     */
    bool load_from_store(const std::shared_ptr<VoxCPMWeightStore>& store);

    /**
     * @brief 构建派生 F32 张量（sinusoidal freq / RoPE cos-sin / positions）
     *        幂等；首次调用有效。
     */
    bool ensure_derived_weights(VoxCPMBackend& backend);

    /**
     * @brief 单步 forward
     *
     * @param ctx   VoxCPMContext（图上下文，no_alloc=true）
     * @param x     ggml ne=[C,T,B] 列主序 F32（物理布局等价 PyTorch [B,T,C]）
     * @param mu    [B, hidden_size]      F32
     * @param t     [B]                   F32  扩散时间步（标量）
     * @param cond  [B, in_channels, T']  F32
     * @param dt    [B]                   F32  步长（mean_mode=False 时恒 0）
     * @param w     [B]                   F32  CFG 引导强度嵌入输入（仅蒸馏模式，
     *                                    nullptr 即普通前向；经 cfg_mlp 注入时间条件）
     * @param condition 仅在同一图且 cond/dt/w 不变时复用；省去 ODE 步间重复节点。
     * @return      ggml ne=[C,T,B] 列主序 F32 速度场（物理布局等价 PyTorch
     *              [B,T,C]，即 dit.py 返回 transpose(1,2) 之前；与 PyTorch
     *              [B,C,T] 返回值比较/喂下游前需 transpose）
     */
    ggml_tensor* forward_single_step(VoxCPMContext& ctx, ggml_tensor* x, ggml_tensor* mu, ggml_tensor* t,
                                     ggml_tensor* cond, ggml_tensor* dt, ggml_tensor* w = nullptr,
                                     LocDiTCondition* condition = nullptr, ggml_tensor* t_emb = nullptr);

    const UnifiedCFMConfig& config() const {
        return config_;
    }
    bool protected_q8() const {
        return protected_q8_;
    }
    const LocDiTWeights& weights() const {
        return weights_;
    }
    int feat_dim() const {
        return config_.in_channels;
    }

    /**
     * @brief 预烘焙的时间条件常量表 [hidden_size, n_timesteps]，非空即每帧可用。
     *
     * 列 k = step k+1 的 time_combined（emb(t_k) + emb(0) [+ emb(cfg_value)]，
     * 保持 forward_single_step 原加法顺序）；由 ensure_derived_weights 用
     * 一次性 scratch 图（同内核同形状）烘焙，与逐帧现算 bit 级一致。
     */
    ggml_tensor* time_emb_table() const {
        return emb_table_;
    }

    /** 设备上下文（由 ensure_derived_weights 初始化） */
    ggml_context* derived_ctx() const {
        return derived_ctx_;
    }
    ggml_backend_buffer_t derived_buffer() const {
        return derived_buffer_;
    }

   private:
    // ---- 图基本块（私有 helper，签名/语义见 .cpp）----
    ggml_tensor* rms_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight) const;
    ggml_tensor* linear(ggml_context* ctx, ggml_tensor* w, ggml_tensor* b, ggml_tensor* x) const;
    ggml_tensor* swiglu_mlp(ggml_context* ctx, ggml_tensor* x, const LocDiTLayerWeights& lw) const;
    ggml_tensor* apply_rope(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, int seq_len) const;
    ggml_tensor* gqa_attention(ggml_context* ctx, ggml_tensor* x, int seq_len, const LocDiTLayerWeights& lw) const;
    ggml_tensor* decoder_layer(ggml_context* ctx, ggml_tensor* x, int seq_len, int layer) const;

    /** per-call 标量 t/dt → [H] time embedding（sinusoidal + Linear-SiLU-Linear） */
    ggml_tensor* time_embedding(ggml_context* ctx, ggml_tensor* scalar, ggml_tensor* w1, ggml_tensor* b1,
                                ggml_tensor* w2, ggml_tensor* b2) const;
    /** sinusoidal_pos_emb(t) → [H]，scale=1000 */
    ggml_tensor* sinusoidal_embedding(ggml_context* ctx, ggml_tensor* scalar) const;

    UnifiedCFMConfig config_;
    LocDiTWeights weights_;
    bool protected_q8_ = false;  // 仅允许同精度重排的蒸馏 MLP 进入九列 I8MM

    // 派生张量（启动时构建一次）
    ggml_context* derived_ctx_ = nullptr;
    ggml_backend_buffer_t derived_buffer_ = nullptr;
    ggml_tensor* sin_freq_table_ = nullptr;     // [hidden_size] F32  sinusoidal pos-emb 频率表
    ggml_tensor* rope_freq_factors_ = nullptr;  // [head_dim/2] F32  = rope_short_factor (传给 ggml_rope_ext)
    ggml_tensor* pos_tensor_ = nullptr;         // [max_length] I32  全 0..L-1 位置索引
    ggml_tensor* emb_table_ = nullptr;          // [hidden_size, n_timesteps] F32 预烘焙时间条件表
    // F32 常量派生（norm 权重 / bias，与 weights_ 中 F16 原件一一对应）：
    // 消除逐 call ggml_cast 图节点（AR 全链路每帧 ~144 个）。源非 F16/F32 时
    // 保持 nullptr，图内回退 to_f32 逐 call 上转。
    std::vector<ggml_tensor*> ln_f32_;             // [2*n_layer] input/post_attention_layernorm
    ggml_tensor* norm_final_f32_ = nullptr;        // [hidden_size] F32
    ggml_tensor* in_proj_bias_f32_ = nullptr;      // [hidden_size] F32
    ggml_tensor* cond_proj_bias_f32_ = nullptr;    // [hidden_size] F32
    ggml_tensor* out_proj_bias_f32_ = nullptr;     // [in_channels] F32
    ggml_tensor* time_mlp_l1_bias_f32_ = nullptr;  // [hidden_size] F32
    ggml_tensor* time_mlp_l2_bias_f32_ = nullptr;  // [hidden_size] F32
    ggml_tensor* dt_mlp_l1_bias_f32_ = nullptr;    // [hidden_size] F32
    ggml_tensor* dt_mlp_l2_bias_f32_ = nullptr;    // [hidden_size] F32
    ggml_tensor* cfg_mlp_l1_bias_f32_ = nullptr;   // [hidden_size] F32（蒸馏模式）
    ggml_tensor* cfg_mlp_l2_bias_f32_ = nullptr;   // [hidden_size] F32（蒸馏模式）
    bool derived_ready_ = false;

    // REPACK Q8_0/Q4_0 派生权重（VOXCPM_DIT_QC=cpu_q8/cpu_q4 启用）。
    // 权重落 ggml-cpu REPACK buft → mul_mat 走 I8MM GEMM（q8_0_4x8/q4_0_8x8）。
    // 编译期需 +i8mm（GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16+i8mm），且运行
    // 期必须绑大核（A55 无 i8mm，混调度会 SIGILL）。
    ggml_context* cpu_derived_ctx_ = nullptr;
    ggml_backend_buffer_t cpu_derived_buffer_ = nullptr;
    // 子集 scope 双 pass 派生的额外 (ctx, buffer) 对（如 attn q8 + mlp q4 混排）
    std::vector<std::pair<ggml_context*, ggml_backend_buffer_t>> cpu_derived_extra_;

    std::shared_ptr<VoxCPMWeightStore> store_;
};

// =============================================================================
// UnifiedCFM - 多步 ODE Euler 求解器
// =============================================================================

struct CFMRunConfig {
    int n_timesteps = 10;
    float cfg_value = 2.0f;
    float temperature = 1.0f;
    float sway_sampling_coef = 1.0f;
    bool use_cfg_zero_star = true;
    bool use_distill = false;  // true 时 forward 走蒸馏单前向分支（cfg_value 即训练 w）
};

class UnifiedCFM {
   public:
    UnifiedCFM(LocDiTModel& estimator, CFMRunConfig cfg = {});

    /**
     * @brief 完整 ODE 求解（CF2 + sway + CFG-zero-star）
     *
     * @param ctx   VoxCPMContext（图上下文，no_alloc=true）
     * @param z     ggml ne=[C,T,B] F32 初始噪声（captured x0，c-fast 布局）
     * @param mu    ggml ne=[H,B]   F32 条件向量（来自 BaseLM + ResidualLM 投影）
     * @param cond  ggml ne=[C,T,B] F32 前一帧 patch
     * @return      ggml ne=[C,T,B] F32 最终 latent（c-fast；物理布局 [B,T,C]）
     */
    ggml_tensor* forward(VoxCPMContext& ctx, ggml_tensor* z, ggml_tensor* mu, ggml_tensor* cond);

    static std::vector<float> compute_t_span(int n_steps, float sway);

    const CFMRunConfig& config() const {
        return cfg_;
    }
    LocDiTModel& estimator() {
        return estimator_;
    }
    /** 调试（蒸馏分支）：set_trace_steps(true) 后 forward 收集每个 Euler 步更新后的 x，
     *  末项即返回值。调用方在 build_forward 前对各项 ggml_set_output，计算后 tensor_get。
     *  用于逐步比较 ggml 执行路径与 PyTorch 参考（量化 QA §4.1 / dit-qat-distill 帧 13 归因）。 */
    void set_trace_steps(bool on) {
        trace_steps_ = on;
    }
    const std::vector<ggml_tensor*>& step_states() const {
        return step_states_;
    }

   private:
    ggml_tensor* optimized_scale(ggml_context* ctx, ggml_tensor* positive, ggml_tensor* negative) const;
    /** 单步 CFG 合并：cat batch=2 → estimator → CFG 合并 → [B, C, T] */
    ggml_tensor* compute_velocity_with_cfg(VoxCPMContext& ctx, ggml_tensor* x, ggml_tensor* mu, ggml_tensor* cond,
                                           float t);
    /** 蒸馏单步：单前向（B=1，无 2B 拼接/CFG 合并），w 烘焙 cfg_value → [B, C, T]；
     *  t_emb 非空 = 烘焙时间条件列（启动期生成，含 t/dt/w 三段之和） */
    ggml_tensor* compute_velocity_distill(VoxCPMContext& ctx, ggml_tensor* x, ggml_tensor* mu, ggml_tensor* cond,
                                          float t, LocDiTCondition* condition, ggml_tensor* t_emb = nullptr);

    LocDiTModel& estimator_;
    CFMRunConfig cfg_;
    bool trace_steps_ = false;
    std::vector<ggml_tensor*> step_states_;
};

}  // namespace voxcpm

#endif  // VOXCPM_UNIFIED_CFM_H
