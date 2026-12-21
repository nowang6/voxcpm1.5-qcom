/**
 * @file unified-cfm.cpp
 * @brief VoxCPM UnifiedCFM (DiT) GGML 实现
 *
 * 单步 LocDiTModel + 多步 UnifiedCFM ODE Euler 求解器。
 * 适配 inference/ 项目基础设施（VoxCPMContext / Backend / WeightStore）。
 */

#include "voxcpm/unified-cfm.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "dit-matmul.h"
#include "dit-qc.h"
#include "ggml-backend.h"
#include "voxcpm/backend.h"
#include "voxcpm/seq-qc.h"
#include "voxcpm/weight-store.h"

namespace voxcpm {

// =============================================================================
// UnifiedCFMConfig::load_from_store
// =============================================================================

void UnifiedCFMConfig::load_from_store(const VoxCPMWeightStore& s) {
    uint32_t u = 0;
    float f = 0.0f;

    if (s.get_u32("voxcpm_dit_config_hidden_size", u)) hidden_size = static_cast<int>(u);
    if (s.get_u32("voxcpm_dit_config_intermediate_size", u)) intermediate_size = static_cast<int>(u);
    if (s.get_u32("voxcpm_dit_config_num_attention_heads", u)) n_heads = static_cast<int>(u);
    if (s.get_u32("voxcpm_dit_config_num_key_value_heads", u)) n_kv_heads = static_cast<int>(u);
    if (s.get_u32("voxcpm_dit_config_num_hidden_layers", u)) n_layer = static_cast<int>(u);
    if (s.get_u32("voxcpm_dit_config_head_dim", u)) head_dim = static_cast<int>(u);
    if (s.get_u32("voxcpm_dit_config_in_channels", u)) in_channels = static_cast<int>(u);
    if (s.get_u32("voxcpm_dit_config_patch_size", u)) patch_size = static_cast<int>(u);
    if (s.get_u32("voxcpm_dit_config_n_timesteps", u)) n_timesteps = static_cast<int>(u);

    if (s.get_f32("voxcpm_dit_config_rms_norm_eps", f)) rms_norm_eps = f;
    if (s.get_f32("voxcpm_dit_config_rope_theta", f)) rope_freq_base = f;
    if (s.get_f32("voxcpm_dit_config_cfg_value", f)) cfg_value = f;
    if (s.get_f32("voxcpm_dit_config_temperature", f)) temperature = f;
    if (s.get_f32("voxcpm_dit_config_sway_sampling_coef", f)) sway_sampling_coef = f;

    // rope_short_factor / long_factor 是 F32 数组（GGUF 直接 <f4 存储）
    if (!s.get_f32_array("voxcpm_dit_config_rope_short_factor", rope_short_factor)) {
        // 兼容 GGUF 中以 i32 存的情况
        std::vector<int> tmp;
        if (s.get_i32_array("voxcpm_dit_config_rope_short_factor", tmp)) {
            rope_short_factor.assign(tmp.begin(), tmp.end());
        }
    }
    if (!s.get_f32_array("voxcpm_dit_config_rope_long_factor", rope_long_factor)) {
        std::vector<int> tmp;
        if (s.get_i32_array("voxcpm_dit_config_rope_long_factor", tmp)) {
            rope_long_factor.assign(tmp.begin(), tmp.end());
        }
    }

    // use_cfg_zero_star 可能存为 U32 或 bool
    bool b = false;
    if (s.get_bool("voxcpm_dit_config_use_cfg_zero_star", b)) {
        use_cfg_zero_star = b;
    } else if (s.get_u32("voxcpm_dit_config_use_cfg_zero_star", u)) {
        use_cfg_zero_star = (u != 0);
    }

    // CFG 蒸馏标志（flatten_config 将 bool 写为 U32，get_bool 不命中时回退 U32）
    if (s.get_bool("voxcpm_dit_config_use_distill", b)) {
        use_distill = b;
    } else if (s.get_u32("voxcpm_dit_config_use_distill", u)) {
        use_distill = (u != 0);
    }

    out_channels = in_channels;
}

// =============================================================================
// LocDiTModel - 构造 / 析构 / 权重加载
// =============================================================================

LocDiTModel::LocDiTModel() = default;

LocDiTModel::~LocDiTModel() {
    for (auto& e : cpu_derived_extra_) {
        if (e.second != nullptr) ggml_backend_buffer_free(e.second);
        if (e.first != nullptr) ggml_free(e.first);
    }
    cpu_derived_extra_.clear();
    if (cpu_derived_buffer_) {
        ggml_backend_buffer_free(cpu_derived_buffer_);
        cpu_derived_buffer_ = nullptr;
    }
    if (cpu_derived_ctx_) {
        ggml_free(cpu_derived_ctx_);
        cpu_derived_ctx_ = nullptr;
    }
    if (derived_buffer_) {
        ggml_backend_buffer_free(derived_buffer_);
        derived_buffer_ = nullptr;
    }
    if (derived_ctx_) {
        ggml_free(derived_ctx_);
        derived_ctx_ = nullptr;
    }
}

bool LocDiTModel::load_from_store(const std::shared_ptr<VoxCPMWeightStore>& store) {
    if (!store || !store->owns_storage()) {
        return false;
    }
    store_ = store;
    config_.load_from_store(*store);
    if (config_.patch_size != 4) {
        std::fprintf(stderr, "[LocDiT] VoxCPM1.5 要求 patch_size=4，实际为 %d\n", config_.patch_size);
        return false;
    }

    auto get = [&](const char* name, ggml_tensor** dst) -> bool {
        ggml_tensor* t = store->get_tensor(name);
        if (!t) {
            std::fprintf(stderr, "[LocDiT] 缺失权重: %s\n", name);
            return false;
        }
        *dst = t;
        return true;
    };

    // 顶层投影
    if (!get("dit.in_proj.weight", &weights_.in_proj_weight)) return false;
    if (!get("dit.in_proj.bias", &weights_.in_proj_bias)) return false;
    if (!get("dit.cond_proj.weight", &weights_.cond_proj_weight)) return false;
    if (!get("dit.cond_proj.bias", &weights_.cond_proj_bias)) return false;
    if (!get("dit.out_proj.weight", &weights_.out_proj_weight)) return false;
    if (!get("dit.out_proj.bias", &weights_.out_proj_bias)) return false;

    // timestep MLPs
    if (!get("dit.time_mlp.linear_1.weight", &weights_.time_mlp_l1_weight)) return false;
    if (!get("dit.time_mlp.linear_1.bias", &weights_.time_mlp_l1_bias)) return false;
    if (!get("dit.time_mlp.linear_2.weight", &weights_.time_mlp_l2_weight)) return false;
    if (!get("dit.time_mlp.linear_2.bias", &weights_.time_mlp_l2_bias)) return false;
    if (!get("dit.delta_time_mlp.linear_1.weight", &weights_.dt_mlp_l1_weight)) return false;
    if (!get("dit.delta_time_mlp.linear_1.bias", &weights_.dt_mlp_l1_bias)) return false;
    if (!get("dit.delta_time_mlp.linear_2.weight", &weights_.dt_mlp_l2_weight)) return false;
    if (!get("dit.delta_time_mlp.linear_2.bias", &weights_.dt_mlp_l2_bias)) return false;

    // CFG 蒸馏 w 嵌入（可选：仅蒸馏 GGUF 含 cfg_mlp 4 键）
    {
        static const char* kCfgKeys[] = {
            "dit.cfg_mlp.linear_1.weight",
            "dit.cfg_mlp.linear_1.bias",
            "dit.cfg_mlp.linear_2.weight",
            "dit.cfg_mlp.linear_2.bias",
        };
        ggml_tensor** cfg_dsts[] = {
            &weights_.cfg_mlp_l1_weight,
            &weights_.cfg_mlp_l1_bias,
            &weights_.cfg_mlp_l2_weight,
            &weights_.cfg_mlp_l2_bias,
        };
        int n_found = 0;
        for (int i = 0; i < 4; ++i) {
            if (store->get_tensor(kCfgKeys[i])) {
                *cfg_dsts[i] = store->get_tensor(kCfgKeys[i]);
                ++n_found;
            }
        }
        // 一致性校验：元数据 use_distill ⟺ cfg_mlp 4 键齐全（半套是导出/量化事故）
        if (config_.use_distill && n_found != 4) {
            std::fprintf(stderr, "[LocDiT] use_distill=true 但 cfg_mlp 键不全（%d/4）：", n_found);
            for (int i = 0; i < 4; ++i) {
                if (!*cfg_dsts[i]) std::fprintf(stderr, " %s", kCfgKeys[i]);
            }
            std::fprintf(stderr, "\n");
            return false;
        }
        if (!config_.use_distill && n_found != 0) {
            std::fprintf(stderr,
                         "[LocDiT] 发现 cfg_mlp 键（%d/4）但元数据 use_distill=false："
                         "导出口径不一致，请重导 GGUF\n",
                         n_found);
            return false;
        }
    }

    // 末层 norm
    if (!get("dit.decoder.norm.weight", &weights_.norm_weight)) return false;

    // n_layer × DecoderLayer（8 层）
    weights_.layers.assign(config_.n_layer, LocDiTLayerWeights{});
    for (int i = 0; i < config_.n_layer; ++i) {
        auto& lw = weights_.layers[i];
        char prefix[64];
        std::snprintf(prefix, sizeof(prefix), "dit.decoder.layers.%d.", i);
        char buf[128];

        std::snprintf(buf, sizeof(buf), "%sself_attn.q_proj.weight", prefix);
        if (!get(buf, &lw.q_proj)) return false;
        std::snprintf(buf, sizeof(buf), "%sself_attn.k_proj.weight", prefix);
        if (!get(buf, &lw.k_proj)) return false;
        std::snprintf(buf, sizeof(buf), "%sself_attn.v_proj.weight", prefix);
        if (!get(buf, &lw.v_proj)) return false;
        std::snprintf(buf, sizeof(buf), "%sself_attn.o_proj.weight", prefix);
        if (!get(buf, &lw.o_proj)) return false;

        std::snprintf(buf, sizeof(buf), "%sinput_layernorm.weight", prefix);
        if (!get(buf, &lw.input_layernorm)) return false;
        std::snprintf(buf, sizeof(buf), "%spost_attention_layernorm.weight", prefix);
        if (!get(buf, &lw.post_attention_layernorm)) return false;

        std::snprintf(buf, sizeof(buf), "%smlp.gate_proj.weight", prefix);
        if (!get(buf, &lw.gate_proj)) return false;
        std::snprintf(buf, sizeof(buf), "%smlp.up_proj.weight", prefix);
        if (!get(buf, &lw.up_proj)) return false;
        std::snprintf(buf, sizeof(buf), "%smlp.down_proj.weight", prefix);
        if (!get(buf, &lw.down_proj)) return false;
    }

    return true;
}

// =============================================================================
// ensure_derived_weights - 启动时一次性构建派生张量
// =============================================================================

bool LocDiTModel::ensure_derived_weights(VoxCPMBackend& backend) {
    if (derived_ready_) return true;

    const int H = config_.hidden_size;
    const int D = config_.head_dim;
    const int L = config_.max_length;
    const int half_H = H / 2;
    const int half_D = D / 2;

    // 派生 ctx：3 个基础 1D 张量 + norm/bias F32 常量（2*n_layer + 8 + 蒸馏 cfg_mlp 2）
    // + 安全余量。容量按上限（蒸馏）声明：多 2 个槽位的开销可忽略，
    // base 模式下声明未用不触发任何分配。
    const int n_ln = 2 * config_.n_layer;
    const int n_cfg = config_.use_distill ? 2 : 0;
    ggml_init_params params = {
        .mem_size = ggml_tensor_overhead() * (12 + n_ln + n_cfg) + 4096,
        .mem_buffer = nullptr,
        .no_alloc = true,
    };
    derived_ctx_ = ggml_init(params);
    if (!derived_ctx_) return false;

    sin_freq_table_ = ggml_new_tensor_1d(derived_ctx_, GGML_TYPE_F32, H);
    rope_freq_factors_ = ggml_new_tensor_1d(derived_ctx_, GGML_TYPE_F32, half_D);
    pos_tensor_ = ggml_new_tensor_1d(derived_ctx_, GGML_TYPE_I32, L);
    // 时间条件烘焙表：必须在 alloc_ctx_tensors 之前声明（统一入 derived_buffer_）
    emb_table_ = ggml_new_tensor_2d(derived_ctx_, GGML_TYPE_F32, H, std::max(1, config_.n_timesteps));

    // ---- F32 常量派生（声明阶段，alloc 后统一灌数据）----
    // norm 权重 / bias 在图内只被 to_f32 上转后消费（mul/add 广播），逐 call
    // ggml_cast 每帧产生 ~144 个图节点。启动时一次性上转成 F32 常量，图内
    // to_f32 对 F32 输入原样返回（零节点）。源为量化类型时不派生，回退逐
    // call 上转（unified 权重中 dit.* norm/bias 恒 F16，量化类型仅防御）。
    ln_f32_.assign(n_ln, nullptr);
    std::vector<ggml_tensor*> f32_consts;  // 声明序（与源一一对应）
    std::vector<ggml_tensor*> f32_sources;
    auto declare_f32 = [&](ggml_tensor* src) -> ggml_tensor* {
        if (src == nullptr || (src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_F32)) {
            return nullptr;
        }
        ggml_tensor* c = ggml_new_tensor_1d(derived_ctx_, GGML_TYPE_F32, ggml_nelements(src));
        f32_consts.push_back(c);
        f32_sources.push_back(src);
        return c;
    };
    for (int i = 0; i < config_.n_layer; ++i) {
        ln_f32_[2 * i] = declare_f32(weights_.layers[i].input_layernorm);
        ln_f32_[2 * i + 1] = declare_f32(weights_.layers[i].post_attention_layernorm);
    }
    norm_final_f32_ = declare_f32(weights_.norm_weight);
    in_proj_bias_f32_ = declare_f32(weights_.in_proj_bias);
    cond_proj_bias_f32_ = declare_f32(weights_.cond_proj_bias);
    out_proj_bias_f32_ = declare_f32(weights_.out_proj_bias);
    time_mlp_l1_bias_f32_ = declare_f32(weights_.time_mlp_l1_bias);
    time_mlp_l2_bias_f32_ = declare_f32(weights_.time_mlp_l2_bias);
    dt_mlp_l1_bias_f32_ = declare_f32(weights_.dt_mlp_l1_bias);
    dt_mlp_l2_bias_f32_ = declare_f32(weights_.dt_mlp_l2_bias);
    cfg_mlp_l1_bias_f32_ = declare_f32(weights_.cfg_mlp_l1_bias);  // 蒸馏模式非空
    cfg_mlp_l2_bias_f32_ = declare_f32(weights_.cfg_mlp_l2_bias);

    derived_buffer_ = ggml_backend_alloc_ctx_tensors(derived_ctx_, backend.raw_backend());
    if (!derived_buffer_) return false;

    // F32 常量灌数据（F16 原件上转；F32 原件直拷）
    for (size_t i = 0; i < f32_consts.size(); ++i) {
        ggml_tensor* c = f32_consts[i];
        ggml_tensor* src = f32_sources[i];
        std::vector<float> host(static_cast<size_t>(ggml_nelements(src)));
        if (src->type == GGML_TYPE_F32) {
            std::memcpy(host.data(), src->data, host.size() * sizeof(float));
        } else {
            f16_to_f32_buf(host.data(), src->data, host.size());
        }
        backend.tensor_set(c, host.data(), 0, host.size() * sizeof(float));
    }

    // sinusoidal freq table: freqs[i] = exp(-log(10000) * (i % half) / (half - 1))
    // 用于 time_embedding 内 mul（与 dit.py:32-34 完全一致）
    {
        std::vector<float> freqs(H);
        const float base = std::log(10000.0f) / static_cast<float>(half_H - 1);
        for (int i = 0; i < H; ++i) {
            freqs[i] = std::exp(-base * static_cast<float>(i % half_H));
        }
        backend.tensor_set(sin_freq_table_, freqs.data());
    }

    // RoPE freq_factors：值为 rope_short_factor 自身（长度 = half_D）
    // ggml_rope_ext 内部会执行 theta[i] = p * inv_freq[i] / c[i]
    // 与 PyTorch minicpm.py:69-73 等价：freqs[p, i] = p * inv_freq[i] / ext_factor[i]
    if (config_.rope_short_factor.size() != static_cast<size_t>(half_D)) {
        std::fprintf(stderr, "[LocDiT] rope_short_factor size=%zu, expected %d\n", config_.rope_short_factor.size(),
                     half_D);
        return false;
    }
    backend.tensor_set(rope_freq_factors_, config_.rope_short_factor.data());

    // positions [0..L-1]
    {
        std::vector<int32_t> pos(L);
        for (int i = 0; i < L; ++i) pos[i] = i;
        backend.tensor_set(pos_tensor_, pos.data());
    }

    // -------------------------------------------------------------------------
    // CPU REPACK 量化派生（VOXCPM_DIT_QC=cpu_q8 / cpu_q4）
    //
    // 直接复用 seq-qc.cpp 的三步法共享实现（derive_seq_q8_0_shadow /
    // derive_seq_q4_0_shadow）：槽位收集后整条 类型/形状/scope/层 过滤 +
    // declare/alloc/fill 与 base/res LM 路径同一口径——源类型（Q4_0/Q8_0
    // 同型直拷、F16 requantize）、scope 分类（strcmp）、层过滤（逗号锚定）不再有
    // 两份漂移的拷贝。I8MM / REPACK buft 前置守卫由共享实现负责。
    // -------------------------------------------------------------------------
    const char* qc_env = std::getenv("VOXCPM_DIT_QC");
    if (qc_env != nullptr && qc_env[0] != '\0' && std::strcmp(qc_env, "off") != 0) {
        const bool q4 = std::strcmp(qc_env, "cpu_q4") == 0;
        const bool q8 = std::strcmp(qc_env, "cpu_q8") == 0;
        if (!q4 && !q8) {
            std::fprintf(stderr, "[LocDiT] VOXCPM_DIT_QC=%s 无效（cpu_q8/cpu_q4），忽略\n", qc_env);
        } else {
            // ---- 槽位构建（每 pass 独立建：derive 内部会就地 erase 过滤）----
            auto build_layer_slots = [&]() {
                std::vector<SeqQCSlot> s;
                s.reserve(static_cast<size_t>(config_.n_layer) * 7);
                for (int li = 0; li < config_.n_layer; ++li) {
                    auto& lw = weights_.layers[static_cast<size_t>(li)];
                    auto push = [&](const char* name, ggml_tensor** slot) {
                        if (slot != nullptr && *slot != nullptr) s.push_back({name, li, *slot, slot});
                    };
                    push("q_proj", &lw.q_proj);
                    push("k_proj", &lw.k_proj);
                    push("v_proj", &lw.v_proj);
                    push("o_proj", &lw.o_proj);
                    push("gate_proj", &lw.gate_proj);
                    push("up_proj", &lw.up_proj);
                    push("down_proj", &lw.down_proj);
                }
                return s;
            };
            auto build_top_slots = [&]() {
                std::vector<SeqQCSlot> s;
                s.reserve(7);
                auto push = [&](const char* name, ggml_tensor** slot) {
                    if (slot != nullptr && *slot != nullptr) s.push_back({name, -1, *slot, slot});
                };
                push("in_proj", &weights_.in_proj_weight);
                push("cond_proj", &weights_.cond_proj_weight);
                push("out_proj", &weights_.out_proj_weight);
                push("time_mlp_l1", &weights_.time_mlp_l1_weight);
                push("time_mlp_l2", &weights_.time_mlp_l2_weight);
                push("dt_mlp_l1", &weights_.dt_mlp_l1_weight);
                push("dt_mlp_l2", &weights_.dt_mlp_l2_weight);
                return s;
            };

            const char* scope_env = std::getenv("VOXCPM_DIT_QC_SCOPE");
            const std::string scope = scope_env ? scope_env : "all";
            const char* layers_env = std::getenv("VOXCPM_DIT_QC_LAYERS");
            const std::string layers = layers_env ? layers_env : "";

            // 子集 scope（attn/mlp）时按补集双 pass，保证"全部 repack"不变量：
            // scope 外张量若留在文件 Q8_0/F16，mul_mat 走通用 vec_dot 慢路径
            // （非 I8MM repack），实测 q4 mlp + 未 repack attn 混排 dit 反而
            // 67.6→118+ ms/帧。请求 q4 → 补集采用 Q8-preference：Q8/F16 源
            // 派生 Q8，已有 Q4 源保持 Q4 并同样 repack（mixed 模型 q/o-Q4 +
            // k/v-Q8 由此共存）；请求 q8 → 补集仍同策略。顶层 7 个小 GEMM
            // 不属 attn/mlp 分类，子集模式单独走 Q8-preference pass。
            std::vector<SeqQCResult> passes;
            std::vector<std::pair<ggml_context*, ggml_backend_buffer_t>> pass_pairs;
            auto run_pass = [&](std::vector<SeqQCSlot> slots, bool pass_q4, const std::string& pass_scope) {
                SeqQCResult r = pass_q4 ? derive_seq_q4_0_shadow(backend, pass_scope, layers, "LocDiT", slots,
                                                                 &cpu_derived_ctx_, &cpu_derived_buffer_)
                                        : derive_seq_q8_0_shadow(backend, pass_scope, layers, "LocDiT", slots,
                                                                 &cpu_derived_ctx_, &cpu_derived_buffer_);
                passes.push_back(r);
                pass_pairs.emplace_back(cpu_derived_ctx_, cpu_derived_buffer_);
                cpu_derived_ctx_ = nullptr;
                cpu_derived_buffer_ = nullptr;
            };

            int total_derived = 0;
            protected_q8_ = dit_preserve_precision(config_.use_distill, q4, scope);
            if (protected_q8_) {
                auto slots = dit_q8_mlp_slots(weights_, scope);
                std::fprintf(stderr,
                             "[LocDiT] 蒸馏精度保护：请求=%s scope=%s，保留 GGUF 精度，仅重排 Q8 MLP（候选=%zu）\n",
                             qc_env, scope.c_str(), slots.size());
                if (!slots.empty()) run_pass(std::move(slots), /*pass_q4=*/false, "mlp");
            } else if (q4 && (scope == "attn" || scope == "mlp")) {
                const std::string complement = (scope == "attn") ? "mlp" : "attn";
                run_pass(build_layer_slots(), /*pass_q4=*/false, complement);
                run_pass(build_layer_slots(), /*pass_q4=*/true, scope);
                run_pass(build_top_slots(), /*pass_q4=*/false, "all");
            } else {
                std::vector<SeqQCSlot> slots = build_layer_slots();
                for (auto& s : build_top_slots()) slots.push_back(s);
                run_pass(std::move(slots), q4, scope);
            }
            for (const auto& r : passes) total_derived += r.derived;

            if (total_derived == 0) {
                // 全部失败：释放全部 pass 产物，保持空 = 禁用标识
                for (auto& p : pass_pairs) {
                    if (p.second != nullptr) ggml_backend_buffer_free(p.second);
                    if (p.first != nullptr) ggml_free(p.first);
                }
            } else {
                // 派生在用：随对象生命周期持久保存
                for (auto& p : pass_pairs) {
                    if (p.first != nullptr || p.second != nullptr) cpu_derived_extra_.emplace_back(p.first, p.second);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 时间条件常量表预烘焙：t_span 逐帧恒定（sway 固定）、dt 恒 0（distill）、
    // w 恒 cfg_value → forward_single_step 的 time_embedding 链
    // （sinusoidal ~8 op + 2×[1024,1024] F16 GEMV ≈ 4MB 权重读）每帧 10 步全部
    // 重复算同样内容，~48MB/帧纯浪费。此处用一次性 scratch 图按**原加法顺序**
    // 烘焙每步 time_combined 列（emb(t_k)+emb(0)[+emb(cfg)]），运行期图内仅剩
    // 一次 view+add。烘焙复用 ggml 同款内核，与逐帧现算 bit 级一致。
    // -------------------------------------------------------------------------
    {
        const int n_steps = config_.n_timesteps;
        std::vector<float> t_span = UnifiedCFM::compute_t_span(n_steps, config_.sway_sampling_coef);
        auto b32l = [](ggml_tensor* c, ggml_tensor* orig) { return c ? c : orig; };
        if (static_cast<int>(t_span.size()) == n_steps + 1 && H > 0) {
            ggml_context* sctx = ggml_init({
                // 每列 ~20 个图对象（sinusoidal ~10 + linear×2 ~5 + 加法/视图 ~5），
                // 外加 graph 对象本身（hash 表数十 KB），留足余量
                .mem_size = ggml_tensor_overhead() * (32 * n_steps + 16) + (1 << 20),
                .mem_buffer = nullptr,
                .no_alloc = true,
            });
            if (sctx != nullptr) {
                // t 序列必须逐位复刻 forward 的累减路径（t -= dt 与 a-(a-b)≠b：
                // 直接取 t_span[k] 会差 1ulp，经 AR 混沌放大改变 stop 时机/帧数——
                // it3c 实证）。标量一律用 arange 常量节点（与 forward_single_step
                // 内联路径同构，t/w 值烙进图 op 参数，无运行期输入张量）。
                std::vector<float> t_host(n_steps);
                {
                    float t = t_span[0];
                    float dt = t_span[0] - t_span[1];
                    for (int step = 1; step <= n_steps; ++step) {
                        t_host[step - 1] = t;
                        t -= dt;
                        if (step < n_steps) dt = t - t_span[static_cast<size_t>(step + 1)];
                    }
                }
                std::vector<ggml_tensor*> cols;
                ggml_cgraph* g = ggml_new_graph(sctx);
                for (int k = 0; k < n_steps; ++k) {
                    ggml_tensor* scalar = ggml_arange(sctx, t_host[k], t_host[k] + 1.0f, 1.0f);
                    ggml_tensor* e_t = time_embedding(sctx, scalar, weights_.time_mlp_l1_weight,
                                                      b32l(time_mlp_l1_bias_f32_, weights_.time_mlp_l1_bias),
                                                      weights_.time_mlp_l2_weight,
                                                      b32l(time_mlp_l2_bias_f32_, weights_.time_mlp_l2_bias));
                    // dt 恒 0（mean_mode=False，distill/base 路径 dt_in 均为零张量）
                    ggml_tensor* zero = ggml_scale(sctx, scalar, 0.0f);
                    ggml_tensor* e_dt = time_embedding(
                        sctx, zero, weights_.dt_mlp_l1_weight, b32l(dt_mlp_l1_bias_f32_, weights_.dt_mlp_l1_bias),
                        weights_.dt_mlp_l2_weight, b32l(dt_mlp_l2_bias_f32_, weights_.dt_mlp_l2_bias));
                    ggml_tensor* sum = ggml_add(sctx, e_t, e_dt);
                    if (config_.use_distill) {
                        // 保持 forward_single_step 的 (emb_t + emb_dt) + emb_cfg 加法顺序
                        ggml_tensor* w = ggml_arange(sctx, config_.cfg_value, config_.cfg_value + 1.0f, 1.0f);
                        ggml_tensor* e_w = time_embedding(
                            sctx, w, weights_.cfg_mlp_l1_weight, b32l(cfg_mlp_l1_bias_f32_, weights_.cfg_mlp_l1_bias),
                            weights_.cfg_mlp_l2_weight, b32l(cfg_mlp_l2_bias_f32_, weights_.cfg_mlp_l2_bias));
                        sum = ggml_add(sctx, sum, e_w);
                    }
                    ggml_build_forward_expand(g, sum);
                    ggml_set_output(sum);  // 防 gallocr 复用，各列 tensor_get 前必须存活
                    cols.push_back(sum);
                }
                if (cols.size() == static_cast<size_t>(n_steps)) {
                    backend.reserve_compute_memory(g, "dit.emb-bake");
                    backend.alloc_graph(g, "dit.emb-bake");
                    if (backend.compute(g) == GGML_STATUS_SUCCESS) {
                        std::vector<float> host(H);
                        for (int k = 0; k < n_steps; ++k) {
                            backend.tensor_get(cols[k], host.data(), 0, host.size() * sizeof(float));
                            backend.tensor_set(emb_table_, host.data(), static_cast<size_t>(k) * H * sizeof(float),
                                               host.size() * sizeof(float));
                        }
                    } else {
                        emb_table_ = nullptr;  // 烘焙失败回退逐帧现算
                    }
                } else {
                    emb_table_ = nullptr;
                }
                ggml_free(sctx);
            } else {
                emb_table_ = nullptr;
            }
        }
    }

    derived_ready_ = true;
    return true;
}

ggml_tensor* LocDiTModel::rms_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight) const {
    // F16 权重需先上转 F32（ggml_add 无 F32+F16 路径）
    ggml_tensor* n = ggml_rms_norm(ctx, x, config_.rms_norm_eps);
    return ggml_mul(ctx, n, to_f32(ctx, weight));
}

ggml_tensor* LocDiTModel::linear(ggml_context* ctx, ggml_tensor* w, ggml_tensor* b, ggml_tensor* x) const {
    // mul_mat 支持 Q4_0 × F32 → F32；bias (F16) 必须上转
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    return ggml_add(ctx, y, to_f32(ctx, b));
}

ggml_tensor* LocDiTModel::swiglu_mlp(ggml_context* ctx, ggml_tensor* x, const LocDiTLayerWeights& lw) const {
    // SwiGLU 融合（GGML_OP_GLU，ggml_swiglu_split）：SiLU(gate)·up 单次遍历，
    // 与 BaseLM 同款（aarch64 同用 v_silu/vmulq，bit 级一致）；省一次
    // [inter,S,B] 全宽读写 + 一个节点同步（AR 循环每帧 36 组 MLP）。
    // 语义仍为 silu(src0)·src1（gate 走 silu），与分步 silu(gate)·up 一致。
    const bool student9 = config_.use_distill;
    ggml_tensor* gate = dit_mul_mat(ctx, lw.gate_proj, x, student9, protected_q8_);
    ggml_tensor* up = dit_mul_mat(ctx, lw.up_proj, x, student9, protected_q8_);
    return dit_mul_mat(ctx, lw.down_proj, ggml_swiglu_split(ctx, gate, up), student9, protected_q8_);
}

ggml_tensor* LocDiTModel::apply_rope(ggml_context* ctx, ggml_tensor* q,
                                     ggml_tensor* /*k*/,  // 已弃用：直接对 q/k 各自调用本函数
                                     int seq_len) const {
    if (q == nullptr) return q;
    // DiT 总是 short_factor（seq ≤ rope_original_max）
    // ggml_rope_ext 公式：theta = positions[i] * powf(base, -2i/n_dims) / c[i]
    // 与 minicpm.py:69-73 等价。
    const int D = config_.head_dim;
    ggml_tensor* pos = ggml_view_1d(ctx, pos_tensor_, seq_len, 0);

    // q/k 是 MUL_MAT 输出的连续 reshape，直接读取即可，无需再复制一次。
    q = ggml_rope_ext(ctx, q, pos, rope_freq_factors_, D, GGML_ROPE_TYPE_NEOX, config_.rope_original_max,
                      config_.rope_freq_base,
                      /*freq_scale=*/1.0f,
                      /*ext_factor=*/0.0f,
                      /*attn_factor=*/1.0f,
                      /*beta_fast=*/0.0f,
                      /*beta_slow=*/0.0f);
    return q;
}

ggml_tensor* LocDiTModel::gqa_attention(ggml_context* ctx, ggml_tensor* x, int seq_len,
                                        const LocDiTLayerWeights& lw) const {
    const int D = config_.head_dim;
    const int nH = config_.n_heads;
    const int nKV = config_.n_kv_heads;

    // x: [H, S, B]（3D，列主序）
    const int B = static_cast<int>(x->ne[2]);

    // mul_mat → q:[nH*D, S, B], k/v:[nKV*D, S, B]
    const bool student9 = config_.use_distill;
    ggml_tensor* q = dit_mul_mat(ctx, lw.q_proj, x, student9);
    ggml_tensor* k = dit_mul_mat(ctx, lw.k_proj, x, student9);
    ggml_tensor* v = dit_mul_mat(ctx, lw.v_proj, x, student9);

    // 先 reshape 到 [D, nH/nKV, S, B]：
    // col-major [nH*D, S, B] → col-major [D, nH, S, B] 是合法 reshape，
    // 这样 (d, h, s, b) 直接对应 (head=h, head_dim=d, seq=s, batch=b)。
    q = ggml_reshape_4d(ctx, q, D, nH, seq_len, B);
    k = ggml_reshape_4d(ctx, k, D, nKV, seq_len, B);
    v = ggml_reshape_4d(ctx, v, D, nKV, seq_len, B);

    // RoPE on q, k（要求 ne[2] == seq_len）。apply_rope 只返回旋转后的 q，
    // k 的旋转结果需要单独处理。
    q = apply_rope(ctx, q, nullptr, seq_len);  // 旋转 q（k 暂跳过）
    if (k != nullptr) {
        k = apply_rope(ctx, k, nullptr, seq_len);  // 旋转 k
    }

    // permute(0, 2, 1, 3)：把 [D, nH, S, B] → [D, S, nH, B] 以匹配 flash_attn_ext 约定
    // (q.ne[0]=D=DK, q.ne[1]=S=N, q.ne[2]=nH)
    q = ggml_permute(ctx, q, 0, 2, 1, 3);  // [D, S, nH, B]
    k = ggml_permute(ctx, k, 0, 2, 1, 3);  // [D, S, nKV, B]
    v = ggml_permute(ctx, v, 0, 2, 1, 3);  // [D, S, nKV, B]

    // GQA：flash_attn_ext 原生支持 nq != nkv，kernel 内用 ik2 = iq2/(nH/nKV)
    // 做 grouped 映射（heads 0..r-1 → kv0，r..2r-1 → kv1，…），与 PyTorch
    // repeat_interleave 语义一致。**不要**用 ggml_repeat 手动扩展——repeat 的
    // 平铺规则是 h % nKV（interleaved），头映射是错的。
    GGML_ASSERT(nH % nKV == 0);

    // Non-causal SDPA via flash_attn_ext
    // 输出 4D ne = [DV, q.ne[2], q.ne[1], q.ne[3]] = [D, nH, S, B]（列主序）。
    // 该布局可直接 reshape_3d 到 [nH*D, S, B] 喂给 o_proj：
    // col-major [D, nH, S, B] 的元素 (d, h, s, b) 偏移 d+h*D+s*D*nH+b*D*nH*S，
    // 等同于 col-major [nH*D, S, B] 的元素 (h*D+d, s, b) 偏移 (h*D+d)+s*nH*D+b*nH*D*S，
    // 故为合法 reshape。
    ggml_tensor* attn =
        ggml_flash_attn_ext(ctx, q, k, v, /*mask=*/nullptr, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
    attn = ggml_reshape_3d(ctx, attn, nH * D, seq_len, B);  // [nH*D, S, B]
    return dit_mul_mat(ctx, lw.o_proj, attn, student9);     // [H, S, B]
}

ggml_tensor* LocDiTModel::decoder_layer(ggml_context* ctx, ggml_tensor* x, int seq_len, int layer) const {
    const LocDiTLayerWeights& lw = weights_.layers[layer];
    // norm 权重走启动时派生的 F32 常量（消逐 call cast 节点）；未派生时回退原件
    ggml_tensor* ln0 = ln_f32_[2 * layer] ? ln_f32_[2 * layer] : lw.input_layernorm;
    ggml_tensor* ln1 = ln_f32_[2 * layer + 1] ? ln_f32_[2 * layer + 1] : lw.post_attention_layernorm;

    ggml_tensor* res = x;
    ggml_tensor* n = rms_norm(ctx, x, ln0);
    ggml_tensor* attn = gqa_attention(ctx, n, seq_len, lw);
    ggml_tensor* h = ggml_add(ctx, res, attn);

    res = h;
    n = rms_norm(ctx, h, ln1);
    ggml_tensor* mlp = swiglu_mlp(ctx, n, lw);
    ggml_tensor* layerout = ggml_add(ctx, res, mlp);
    return layerout;
}

ggml_tensor* LocDiTModel::sinusoidal_embedding(ggml_context* ctx, ggml_tensor* scalar) const {
    // 与 dit.py:28-35 一致：emb = scale * x.unsqueeze(1) * freqs.unsqueeze(0)
    // 然后 cat(sin, cos, dim=-1) → [B, H]
    const int H = config_.hidden_size;
    const int half_H = H / 2;
    const float scale = 1000.0f;

    // scalar shape: [B] F32
    ggml_tensor* s_view = ggml_reshape_1d(ctx, scalar, scalar->ne[0]);
    ggml_tensor* freq_half = ggml_view_1d(ctx, sin_freq_table_, half_H, 0);

    // broadcast [B, 1] * [1, half_H] = [B, half_H]
    ggml_tensor* s_b = ggml_repeat(ctx, ggml_reshape_2d(ctx, s_view, 1, scalar->ne[0]),
                                   ggml_new_tensor_2d(ctx, GGML_TYPE_F32, half_H, scalar->ne[0]));
    ggml_tensor* f_b = ggml_repeat(ctx, ggml_reshape_2d(ctx, freq_half, half_H, 1),
                                   ggml_new_tensor_2d(ctx, GGML_TYPE_F32, half_H, scalar->ne[0]));
    ggml_tensor* emb = ggml_mul(ctx, f_b, ggml_scale(ctx, s_b, scale));

    ggml_tensor* sin_emb = ggml_sin(ctx, emb);
    ggml_tensor* cos_emb = ggml_cos(ctx, emb);
    return ggml_concat(ctx, sin_emb, cos_emb, 0);  // [H, B] (列主序：ne[0]=H, ne[1]=B)
}

ggml_tensor* LocDiTModel::time_embedding(ggml_context* ctx, ggml_tensor* scalar, ggml_tensor* w1, ggml_tensor* b1,
                                         ggml_tensor* w2, ggml_tensor* b2) const {
    // scalar: [B] F32
    ggml_tensor* s = sinusoidal_embedding(ctx, scalar);  // [H, B]
    ggml_tensor* h = linear(ctx, w1, b1, s);             // [H, B]
    h = ggml_silu(ctx, h);
    return linear(ctx, w2, b2, h);  // [H, B]
}

// =============================================================================
// forward_single_step
// =============================================================================

ggml_tensor* LocDiTModel::forward_single_step(VoxCPMContext& vctx, ggml_tensor* x, ggml_tensor* mu, ggml_tensor* t,
                                              ggml_tensor* cond, ggml_tensor* dt, ggml_tensor* w,
                                              LocDiTCondition* condition, ggml_tensor* t_emb) {
    ggml_context* ctx = vctx.raw_context();

    // 输入形状（DiT 列主序约定；B 维度由 ne[2] 决定）：
    //   x:     ne=[C, T, B]        PyTorch [B, C, T]
    //   mu:    ne=[H, B]           PyTorch [B, H]
    //   t:     ne=[B]              扩散时间
    //   cond:  ne=[C, T', B]       PyTorch [B, C, T']
    //   dt:    ne=[B]              mean_mode=False 时恒 0
    //   w:     ne=[B]              蒸馏 w 嵌入输入（nullptr 即普通前向）
    //   t_emb: [H]                 预烘焙时间条件列（非空时 t/dt/w 可为 nullptr）
    VOXCPM_ASSERT(x != nullptr && mu != nullptr && cond != nullptr);
    VOXCPM_ASSERT(t_emb != nullptr || (t != nullptr && dt != nullptr));
    VOXCPM_ASSERT(ggml_n_dims(x) >= 2);
    VOXCPM_ASSERT(ggml_n_dims(mu) >= 1);
    VOXCPM_ASSERT(t == nullptr || ggml_n_dims(t) == 1);
    VOXCPM_ASSERT(ggml_n_dims(cond) >= 2);
    VOXCPM_ASSERT(dt == nullptr || ggml_n_dims(dt) == 1);
    VOXCPM_ASSERT(x->ne[0] == config_.in_channels);
    VOXCPM_ASSERT(cond->ne[0] == config_.in_channels);

    const int B = static_cast<int>(std::max<int64_t>(1, x->ne[2]));
    const int T = static_cast<int>(x->ne[1]);
    // cond 与 x 的序列长度相互独立（API 以独立张量接收，见 dit_forward.cpp 的 T_cond 构建）
    const int T_cond = static_cast<int>(cond->ne[1]);
    const int H = config_.hidden_size;
    const int PC = 1 + T_cond + T;                          // prefix (mu+t) + cond_T' + x_T
    VOXCPM_ASSERT(std::max<int64_t>(1, cond->ne[2]) == B);  // 拼接沿 batch 维要求 B 一致

    // bias 优先走启动时派生的 F32 常量（消逐 call cast 节点）
    auto b32 = [](ggml_tensor* c, ggml_tensor* orig) { return c ? c : orig; };

    // ------- in_proj / cond_proj 直接 3D mul_mat（广播到 batch 维） -------
    ggml_tensor* in_bias_f32 = b32(in_proj_bias_f32_, weights_.in_proj_bias);
    ggml_tensor* cond_bias_f32 = b32(cond_proj_bias_f32_, weights_.cond_proj_bias);
    ggml_tensor* x_proj = ggml_add(ctx, ggml_mul_mat(ctx, weights_.in_proj_weight, x),  // [H, T, B]
                                   in_bias_f32);                                        // broadcast [H] -> [H, T, B]
    LocDiTCondition local_condition;
    auto& shared = condition ? *condition : local_condition;
    if (!shared.projection)
        shared.projection = ggml_add(ctx, ggml_mul_mat(ctx, weights_.cond_proj_weight, cond), cond_bias_f32);
    ggml_tensor* c_proj = shared.projection;

    // ------- time embedding + delta_time embedding -------
    // t_emb 非空 = 启动期烘焙的常量列（emb(t)+emb(0)[+emb(cfg)]，含原加法顺序），
    // 跳过整条 sinusoidal+MLP 链（每步 ~4MB 常量权重 GEMV + ~13 op）；nullptr
    // 回退逐帧现算（烘焙失败兜底，语义不变）。
    ggml_tensor* time_combined;
    if (t_emb != nullptr) {
        VOXCPM_ASSERT(ggml_n_dims(t_emb) == 1 && t_emb->ne[0] == static_cast<int64_t>(config_.hidden_size));
        time_combined = t_emb;  // [H]
    } else {
        time_combined =
            time_embedding(ctx, t, weights_.time_mlp_l1_weight, b32(time_mlp_l1_bias_f32_, weights_.time_mlp_l1_bias),
                           weights_.time_mlp_l2_weight, b32(time_mlp_l2_bias_f32_, weights_.time_mlp_l2_bias));
        if (!shared.dt_embedding)
            shared.dt_embedding =
                time_embedding(ctx, dt, weights_.dt_mlp_l1_weight, b32(dt_mlp_l1_bias_f32_, weights_.dt_mlp_l1_bias),
                               weights_.dt_mlp_l2_weight, b32(dt_mlp_l2_bias_f32_, weights_.dt_mlp_l2_bias));
        time_combined = ggml_add(ctx, time_combined, shared.dt_embedding);  // [H, B]

        // CFG 蒸馏：w → sinusoidal → cfg_mlp → 叠加到时间条件（与 PyTorch 的
        // current_time = time_mlp(t)+delta_time_mlp(dt)+cfg_mlp(w) 加法顺序一致）
        if (w != nullptr) {
            VOXCPM_ASSERT(ggml_n_dims(w) == 1);
            VOXCPM_ASSERT(weights_.cfg_mlp_l1_weight != nullptr && weights_.cfg_mlp_l2_weight != nullptr);
            if (!shared.cfg_embedding)
                shared.cfg_embedding = time_embedding(
                    ctx, w, weights_.cfg_mlp_l1_weight, b32(cfg_mlp_l1_bias_f32_, weights_.cfg_mlp_l1_bias),
                    weights_.cfg_mlp_l2_weight, b32(cfg_mlp_l2_bias_f32_, weights_.cfg_mlp_l2_bias));
            time_combined = ggml_add(ctx, time_combined, shared.cfg_embedding);
        }
    }

    // mu [H, B] + time_combined [H, B] = [H, B]; reshape 到 [H, 1, B]
    ggml_tensor* mu_with_time = ggml_add(ctx, mu, time_combined);
    ggml_tensor* mu_token = ggml_reshape_3d(ctx, mu_with_time, H, 1, B);  // [H, 1, B]

    // ------- 拼接 [mu_token | c_proj | x_proj] along seq -------
    ggml_tensor* mid = ggml_concat(ctx, mu_token, c_proj, 1);  // [H, 1+T_cond, B]
    ggml_tensor* seq = ggml_concat(ctx, mid, x_proj, 1);       // [H, 1+T_cond+T, B]

    // ------- decoder 8 层（非因果） -------
    ggml_tensor* hidden = seq;
    for (int i = 0; i < config_.n_layer; ++i) {
        hidden = decoder_layer(ctx, hidden, PC, i);
    }
    hidden = rms_norm(ctx, hidden, b32(norm_final_f32_, weights_.norm_weight));  // [H, PC, B]

    // 取末尾 T 个 token（x 部分；前面是 mu_token + T_cond 个 cond token）
    ggml_tensor* x_hidden =
        ggml_view_3d(ctx, hidden, H, T, B, hidden->nb[1], hidden->nb[2], (1 + T_cond) * hidden->nb[1]);
    // out_proj（同样直接 3D mul_mat）
    ggml_tensor* out_bias_f32 = b32(out_proj_bias_f32_, weights_.out_proj_bias);
    ggml_tensor* v_pred = ggml_add(ctx, ggml_mul_mat(ctx, weights_.out_proj_weight, x_hidden),  // [C, T, B]
                                   out_bias_f32);
    return v_pred;  // [C, T, B]
}

// =============================================================================
// UnifiedCFM
// =============================================================================

UnifiedCFM::UnifiedCFM(LocDiTModel& estimator, CFMRunConfig cfg)
    : estimator_(estimator), cfg_(cfg) {}

std::vector<float> UnifiedCFM::compute_t_span(int n_steps, float sway) {
    VOXCPM_ASSERT(n_steps > 0);
    std::vector<float> t_span(static_cast<size_t>(n_steps) + 1);
    for (int i = 0; i <= n_steps; ++i) {
        const float base = 1.0f - static_cast<float>(i) / static_cast<float>(n_steps);
        t_span[static_cast<size_t>(i)] = base + sway * (std::cos(static_cast<float>(M_PI_2) * base) - 1.0f + base);
    }
    return t_span;
}

ggml_tensor* UnifiedCFM::optimized_scale(ggml_context* ctx, ggml_tensor* positive, ggml_tensor* negative) const {
    // CFG-Zero* 最优缩放因子 st* = <pos, neg> / (||neg||^2 + eps)。
    // 逐 batch 独立计算：对齐 sampler.py::optimized_scale 的
    // view(b, -1) + sum(dim=1, keepdim=True)（每 batch 一个标量，[B,1]）。
    // positive/negative: [C, T, B]（列主序 contiguous）。先折叠为 [C*T, B]
    // 再 sum_rows → [1, B]，最后 reshape 成 [1, 1, B] 便于广播到 [C, T, B]。
    VOXCPM_ASSERT(positive != nullptr && negative != nullptr);
    // B==1 时 [C,T,1] 的 ggml_n_dims==2，用 ne[2] 判 3D 语义
    VOXCPM_ASSERT(positive->ne[2] >= 1 && ggml_n_dims(positive) >= 2 && positive->type == GGML_TYPE_F32);
    VOXCPM_ASSERT(ggml_is_contiguous(positive) && ggml_is_contiguous(negative));

    const int64_t CT = positive->ne[0] * positive->ne[1];
    const int64_t B = positive->ne[2];
    VOXCPM_ASSERT(negative->ne[0] == positive->ne[0] && negative->ne[1] == positive->ne[1] && negative->ne[2] == B);

    ggml_tensor* dot = ggml_sum_rows(ctx, ggml_reshape_2d(ctx, ggml_mul(ctx, positive, negative), CT, B));    // [1, B]
    ggml_tensor* norm2 = ggml_sum_rows(ctx, ggml_reshape_2d(ctx, ggml_mul(ctx, negative, negative), CT, B));  // [1, B]
    ggml_tensor* eps_t = ggml_arange(ctx, 1e-8f, 1e-8f + 1.0f, 1.0f);                                         // [1]
    ggml_tensor* denom = ggml_add(ctx, norm2, eps_t);  // [1, B]（eps 广播）
    ggml_tensor* st = ggml_div(ctx, dot, denom);       // [1, B]
    return ggml_reshape_3d(ctx, st, 1, 1, B);          // [1, 1, B]
}

ggml_tensor* UnifiedCFM::compute_velocity_with_cfg(VoxCPMContext& ctx, ggml_tensor* x, ggml_tensor* mu,
                                                   ggml_tensor* cond, float t) {
    ggml_context* raw = ctx.raw_context();
    const int C = estimator_.feat_dim();
    const int T = static_cast<int>(x->ne[1]);
    const int B = static_cast<int>(x->ne[2]);

    // CFG 2B：cond/uncond 沿 batch 维拼接
    // x_cat   = [x; x]              [C, T, 2B]
    // mu_cat  = [mu; zero_mu]       [H, 2B]
    // cond_cat= [cond; cond]        [C, T, 2B]
    const int B2 = 2 * B;

    ggml_tensor* x_cat = ggml_concat(raw, x, x, /*dim=*/2);
    ggml_tensor* cond_cat = ggml_concat(raw, cond, cond, /*dim=*/2);

    // mu_cat = concat([mu, zero_mu]) ; zero_mu = zeros [H, B]
    // 用 mul 0 派生零张量：no_alloc 图里 ggml_new_tensor 的缓冲区内容未定义，
    // 不能直接当零向量用。
    ggml_tensor* zero_mu = ggml_scale(raw, mu, 0.0f);
    ggml_tensor* mu_cat = ggml_concat(raw, mu, zero_mu, /*dim=*/1);  // [H, 2B]

    // t_cat / dt_cat = [t; t] (B 各 batch 都是同一个标量)
    // t 是 float 标量，先构造 [1] 张量再 repeat 到 [2B]
    ggml_tensor* t_1 = ggml_arange(raw, t, t + 1.0f, 1.0f);                                  // [1]
    ggml_tensor* t_cat = ggml_repeat(raw, t_1, ggml_new_tensor_1d(raw, GGML_TYPE_F32, B2));  // [2B]
    // dt 始终为 0（mean_mode=False），直接用 graph 节点构造零张量，
    // 不走 tensor_set 避免外部 buffer 分配
    ggml_tensor* dt_cat = ggml_scale(raw, t_cat, 0.0f);  // [2B] 全 0

    // 单次 forward → v_pred [C, T, 2B]
    ggml_tensor* v_pred = estimator_.forward_single_step(ctx, x_cat, mu_cat, t_cat, cond_cat, dt_cat);

    // split v_pred → v_cond [C, T, B] / v_uncond [C, T, B]
    ggml_tensor* v_cond = ggml_view_3d(raw, v_pred, C, T, B, v_pred->nb[1], v_pred->nb[2],
                                       /*offset=*/0);
    ggml_tensor* v_uncond = ggml_view_3d(raw, v_pred, C, T, B, v_pred->nb[1], v_pred->nb[2],
                                         /*offset=*/B * v_pred->nb[2]);

    // CFG 合并
    if (cfg_.use_cfg_zero_star) {
        // st [1,1,B]：逐 batch 标量，repeat 后与 [C,T,B] 逐元素相乘
        ggml_tensor* st = optimized_scale(raw, v_cond, v_uncond);  // [1, 1, B]
        ggml_tensor* st_full = ggml_repeat(raw, st, v_uncond);     // [C, T, B]
        ggml_tensor* uncond_scaled = ggml_mul(raw, v_uncond, st_full);
        ggml_tensor* diff = ggml_sub(raw, v_cond, uncond_scaled);
        ggml_tensor* cfg_scaled = ggml_scale(raw, diff, cfg_.cfg_value);
        return ggml_add(raw, uncond_scaled, cfg_scaled);
    }
    ggml_tensor* diff = ggml_sub(raw, v_cond, v_uncond);
    ggml_tensor* cfg_scaled = ggml_scale(raw, diff, cfg_.cfg_value);
    return ggml_add(raw, v_uncond, cfg_scaled);
}

ggml_tensor* UnifiedCFM::compute_velocity_distill(VoxCPMContext& ctx, ggml_tensor* x, ggml_tensor* mu,
                                                  ggml_tensor* cond, float t, LocDiTCondition* condition,
                                                  ggml_tensor* t_emb) {
    // 蒸馏单步：CFG 已烘焙进学生 w 嵌入（cfg_value 即训练 w），每步仅 1 次
    // 估计器前向。对齐 distill_solver（use_dt_embed=False）：d_in 恒 0、
    // w_t = cfg_value 构图期烘焙。B 恒 1（tts-bin 单请求），t/w 用 arange
    // 生成 [1] 常量；若未来放开 B>1，按 base 路径 t_cat 的 repeat 方式扩。
    // t_emb 非空 = 启动期烘焙常量列（含 t/dt/w 三段之和），跳过标量构造。
    ggml_context* raw = ctx.raw_context();
    if (t_emb != nullptr) {
        return estimator_.forward_single_step(ctx, x, mu, /*t=*/nullptr, cond,
                                              /*dt=*/nullptr, /*w=*/nullptr, condition, t_emb);
    }
    const int B = static_cast<int>(std::max<int64_t>(1, x->ne[2]));

    ggml_tensor* t_in = ggml_arange(raw, t, t + 1.0f, 1.0f);  // [1]
    if (B > 1) {
        t_in = ggml_repeat(raw, t_in, ggml_new_tensor_1d(raw, GGML_TYPE_F32, B));
    }
    ggml_tensor* dt_in = ggml_scale(raw, t_in, 0.0f);                                   // [B] 全 0
    ggml_tensor* w_in = ggml_arange(raw, cfg_.cfg_value, cfg_.cfg_value + 1.0f, 1.0f);  // [1]
    if (B > 1) {
        w_in = ggml_repeat(raw, w_in, ggml_new_tensor_1d(raw, GGML_TYPE_F32, B));
    }
    return estimator_.forward_single_step(ctx, x, mu, t_in, cond, dt_in, w_in, condition);
}

ggml_tensor* UnifiedCFM::forward(VoxCPMContext& ctx, ggml_tensor* z, ggml_tensor* mu, ggml_tensor* cond) {
    VOXCPM_ASSERT(z != nullptr && mu != nullptr && cond != nullptr);
    VOXCPM_ASSERT(ggml_n_dims(z) >= 2);
    VOXCPM_ASSERT(ggml_n_dims(mu) >= 1);
    VOXCPM_ASSERT(ggml_n_dims(cond) >= 2);

    ggml_context* raw = ctx.raw_context();
    const std::vector<float> t_span = compute_t_span(cfg_.n_timesteps, cfg_.sway_sampling_coef);
    int n_steps = static_cast<int>(t_span.size()) - 1;
    const int zero_init_steps = std::max(1, static_cast<int>(t_span.size() * 0.04f));

    // 调试：VOXCPM_DIT_TRUNC_STEPS=k 只跑前 k 个 Euler 步（用于逐步二分定位数值污染）
    if (const char* ts = std::getenv("VOXCPM_DIT_TRUNC_STEPS")) {
        const int k = std::atoi(ts);
        if (k > 0 && k < n_steps) n_steps = k;
    }
    step_states_.clear();

    // temperature 缩放：temperature=1.0 跳过 mul 节点
    ggml_tensor* x = (cfg_.temperature == 1.0f) ? z : ggml_scale(raw, z, cfg_.temperature);

    // CFG 蒸馏分支：每步单前向（无 2B 双分支 / CFG-Zero* / 零初始化步），
    // 网格与 base 分支完全一致（对齐 distill_solver）
    if (cfg_.use_distill) {
        // cond、dt=0、w 在各 Euler 步不变；相同图节点每帧仍重新计算一次。
        LocDiTCondition condition;
        float t = t_span[0];
        float dt = t_span[0] - t_span[1];
        // 时间条件常量表（启动期烘焙）：第 k+1 步用列 k；表宽按 n_timesteps 烘焙，
        // TRUNC_STEPS 截断时仍取前 n_steps 列，索引安全。
        // VOXCPM_DIT_EMB_BAKE_OFF=1：回退逐帧现算（A/B 定位烘焙数值差异用）
        ggml_tensor* emb_table = estimator_.time_emb_table();
        if (emb_table != nullptr && std::getenv("VOXCPM_DIT_EMB_BAKE_OFF") != nullptr) {
            std::fprintf(stderr, "[LocDiT] EMB_BAKE_OFF：回退逐帧现算\n");
            emb_table = nullptr;
        }
        // 烘焙表按 GGUF n_timesteps/sway 的时间表生成；运行期步数或 sway 不同（--timesteps 覆盖）时
        // 各步 t_k 不同，列宽足够也不能套用，须回退逐帧现算（tests/cfm_test.cpp 覆盖 5 步对 10 列表）。
        if (emb_table != nullptr && (cfg_.n_timesteps != estimator_.config().n_timesteps ||
                                     cfg_.sway_sampling_coef != estimator_.config().sway_sampling_coef)) {
            emb_table = nullptr;
        }
        const int64_t H_sz = estimator_.config().hidden_size;
        for (int step = 1; step <= n_steps; ++step) {
            ggml_tensor* t_emb = nullptr;
            if (emb_table != nullptr && emb_table->ne[1] >= static_cast<int64_t>(n_steps)) {
                t_emb = ggml_view_1d(raw, emb_table, H_sz, static_cast<size_t>(step - 1) * H_sz * sizeof(float));
            }
            ggml_tensor* dx = compute_velocity_distill(ctx, x, mu, cond, t, &condition, t_emb);
            x = ggml_sub(raw, x, ggml_scale(raw, dx, dt));
            if (trace_steps_) step_states_.push_back(x);
            t -= dt;
            if (step < n_steps) {
                dt = t - t_span[static_cast<size_t>(step + 1)];
            }
        }
        return x;
    }

    float t = t_span[0];
    float dt = t_span[0] - t_span[1];

    for (int step = 1; step <= n_steps; ++step) {
        ggml_tensor* dx = nullptr;

        if (cfg_.use_cfg_zero_star && step <= zero_init_steps) {
            // CFG-zero-star: 前 ~4% 步用零速度
            dx = ggml_scale(raw, x, 0.0f);
        } else {
            dx = compute_velocity_with_cfg(ctx, x, mu, cond, t);
        }

        x = ggml_sub(raw, x, ggml_scale(raw, dx, dt));
        t -= dt;
        if (step < n_steps) {
            dt = t - t_span[static_cast<size_t>(step + 1)];
        }
    }
    return x;
}

}  // namespace voxcpm
