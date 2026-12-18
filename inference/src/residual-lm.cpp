/**
 * @file residual-lm.cpp
 * @brief VoxCPM Residual LM 单步解码（阶段④）+ 全序列前向（阶段⑤' Prefill）
 *        GGML 实现
 *
 * 逻辑逐行对齐 model-export/lm/residual.py::ResidualLMStep.forward_step（本仓
 * 导出实现）与原仓 voxcpm.py 自回归循环（_inference L895-899 + L857-859）。
 *
 * 与 base-lm.cpp 图拓扑逐节点一致（同一个 MiniCPMModel，仅层数 24→6、
 * 无 fsq/stop、双输入相加、输出换 mu 拼接）：
 * - 持久 KV cache：2*n_layer 个 F16 张量 [D, max_length, nKV, B]，独立
 *   backend buffer；图内经 ggml_cpy 写槽位 view（post-rope 的 k），作为
 *   sink 节点；
 * - attention 的 K/V 直读持久 cache 前缀视图 [0..position]（零拷贝，旧实现
 *   concat 物化整个前缀是长文 decode 的 O(L²) 流量瓶颈）；cache view 与写
 *   本步槽位的 cpy 间无天然依赖边，靠把 ×0 写入校验和广播加到 q 上建立
 *   排序边（flash 先写后读由拓扑序保证）；
 * - position 是构图期常量（槽位偏移 + 前缀长度），每步重建图；
 * - mu = lm_to_dit_proj(fsq_lm_hidden) + res_to_dit_proj(residual_hidden)。
 */

#include "voxcpm/residual-lm.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "voxcpm/backend.h"
#include "voxcpm/seq-qc.h"
#include "voxcpm/weight-store.h"

namespace voxcpm {

// =============================================================================
// ResidualLMConfig::load_from_store
// =============================================================================

void ResidualLMConfig::load_from_store(const VoxCPMWeightStore& s) {
    uint32_t u = 0;
    float f = 0.0f;

    // 层数：residual_lm 专用键；其余与 base_lm 共享 voxcpm_lm_config_*
    if (s.get_u32("voxcpm_lm_config_residual_num_hidden_layers", u)) n_layer = static_cast<int>(u);

    if (s.get_u32("voxcpm_lm_config_hidden_size", u)) hidden_size = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_intermediate_size", u)) intermediate_size = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_num_attention_heads", u)) n_heads = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_num_key_value_heads", u)) n_kv_heads = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_head_dim", u)) head_dim = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_max_length", u)) max_length = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_max_position_embeddings", u)) max_position_embeddings = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_original_max_position_embeddings", u))
        original_max_position_embeddings = static_cast<int>(u);

    if (s.get_f32("voxcpm_lm_config_rms_norm_eps", f)) rms_norm_eps = f;
    if (s.get_f32("voxcpm_lm_config_rope_theta", f)) rope_freq_base = f;

    // rope_short/long_factor 是 F32 数组（GGUF 直接 <f4 存储），兼容 i32 存法
    if (!s.get_f32_array("voxcpm_lm_config_rope_short_factor", rope_short_factor)) {
        std::vector<int> tmp;
        if (s.get_i32_array("voxcpm_lm_config_rope_short_factor", tmp)) {
            rope_short_factor.assign(tmp.begin(), tmp.end());
        }
    }
    if (!s.get_f32_array("voxcpm_lm_config_rope_long_factor", rope_long_factor)) {
        std::vector<int> tmp;
        if (s.get_i32_array("voxcpm_lm_config_rope_long_factor", tmp)) {
            rope_long_factor.assign(tmp.begin(), tmp.end());
        }
    }

    // KV 容量运行时压小（VOXCPM_KV_MAX_LEN，与 base-lm.cpp 同款 helper 同语义）：
    // 只许压小不许放大；本模型图内步长直接消费 config_.max_length，单源覆盖即可。
    // base/res 读同一 env + 同一 GGUF 键，编排层 base==res 一致性检查天然满足。
    {
        const char* env = std::getenv("VOXCPM_KV_MAX_LEN");
        const int v = env ? std::atoi(env) : 0;
        if (v > 0 && v < max_length) {
            std::fprintf(stderr, "[ResLM] KV 容量覆盖：%d → %d（VOXCPM_KV_MAX_LEN）\n", max_length, v);
            max_length = v;
        }
    }
}

// =============================================================================
// ResidualLMModel - 构造 / 析构 / 权重加载
// =============================================================================

ResidualLMModel::ResidualLMModel() = default;

ResidualLMModel::~ResidualLMModel() {
    if (derived_buffer_) {
        ggml_backend_buffer_free(derived_buffer_);
        derived_buffer_ = nullptr;
    }
    if (derived_ctx_) {
        ggml_free(derived_ctx_);
        derived_ctx_ = nullptr;
    }
    if (seq_buffer_) {
        ggml_backend_buffer_free(seq_buffer_);
        seq_buffer_ = nullptr;
    }
    if (seq_ctx_) {
        ggml_free(seq_ctx_);
        seq_ctx_ = nullptr;
    }
    if (step_buffer_) {
        ggml_backend_buffer_free(step_buffer_);
        step_buffer_ = nullptr;
    }
    if (step_ctx_) {
        ggml_free(step_ctx_);
        step_ctx_ = nullptr;
    }
}

bool ResidualLMModel::load_from_store(const std::shared_ptr<VoxCPMWeightStore>& store) {
    if (!store || !store->owns_storage()) {
        return false;
    }
    store_ = store;
    config_.load_from_store(*store);

    auto get = [&](const char* name, ggml_tensor** dst) -> bool {
        ggml_tensor* t = store->get_tensor(name);
        if (!t) {
            std::fprintf(stderr, "[ResLM] 缺失权重: %s\n", name);
            return false;
        }
        *dst = t;
        return true;
    };

    // 末层 norm
    if (!get("residual_lm.norm.weight", &norm_weight_)) return false;

    // n_layer × DecoderLayer
    layers_.assign(config_.n_layer, ResidualLMLayerWeights{});
    for (int i = 0; i < config_.n_layer; ++i) {
        auto& lw = layers_[i];
        char prefix[64];
        std::snprintf(prefix, sizeof(prefix), "residual_lm.layers.%d.", i);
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

    // mu 拼接两个投影（带 bias）
    if (!get("lm_to_dit_proj.weight", &head_.lm_to_dit_w)) return false;
    if (!get("lm_to_dit_proj.bias", &head_.lm_to_dit_b)) return false;
    if (!get("res_to_dit_proj.weight", &head_.res_to_dit_w)) return false;
    if (!get("res_to_dit_proj.bias", &head_.res_to_dit_b)) return false;

    // 校验模式：VOXCPM_RESLM_DEQ_F32=1 → Q8_0 权重反量化为 F32 后再参与
    // mul_mat（激活不再被动态量化），与 torch 纯 F32 参考对拍证明连线正确
    const char* deq_env = std::getenv("VOXCPM_RESLM_DEQ_F32");
    deq_f32_ = deq_env && deq_env[0] != '\0' && std::strcmp(deq_env, "0") != 0;

    return true;
}

// =============================================================================
// ensure_derived_weights - 启动时一次性构建派生张量
// =============================================================================

void ResidualLMModel::set_kv_capacity(int v) {
    // 编排层自动收缩（= prefill 长度 + AR 帧数上限）：语义与 VOXCPM_KV_MAX_LEN
    // 一致——只许压小不许放大、env 人工覆盖在 load 时先行（取二者更小值）；
    // 单源覆盖即可（本模型图内步长直接消费 max_length）。必须在
    // ensure_derived_weights 之前调用（派生张量按容量一次性分配，分配后 no-op）。
    if (v <= 0 || derived_ready_ || v >= config_.max_length) return;
    std::fprintf(stderr, "[ResLM] KV 容量自动收缩：%d → %d（prefill + AR 帧数上限）\n", config_.max_length, v);
    config_.max_length = v;
}

bool ResidualLMModel::ensure_derived_weights(VoxCPMBackend& backend) {
    if (derived_ready_) return true;

    const int D = config_.head_dim;
    const int nKV = config_.n_kv_heads;
    const int L = config_.max_length;
    const int half_D = D / 2;

    // 派生 ctx：rope factors + positions（单步 + 全序列表）+ 2*n_layer 个 KV
    // cache 张量（DEQ_F32 模式下再 + 每个 Q8_0 权重一个 F32 反量化副本）。
    // 副本数按权重实际类型先数后建 ctx（与下方 deq_list 收集口径一致），
    // 硬编码只适配当前 n_layer，换模型变体会 ctx 池溢出 abort
    size_t n_deq = 0;
    if (deq_f32_) {
        auto is_q8 = [](const ggml_tensor* t) { return t != nullptr && t->type == GGML_TYPE_Q8_0; };
        for (const auto& lw : layers_) {
            n_deq += is_q8(lw.q_proj) + is_q8(lw.k_proj) + is_q8(lw.v_proj) + is_q8(lw.o_proj) + is_q8(lw.gate_proj) +
                     is_q8(lw.up_proj) + is_q8(lw.down_proj);
        }
        n_deq += is_q8(head_.lm_to_dit_w) + is_q8(head_.res_to_dit_w);
    }
    const size_t n_tensors = 4 + 2u * static_cast<size_t>(config_.n_layer) + n_deq;
    ggml_init_params params = {
        .mem_size = ggml_tensor_overhead() * n_tensors + 4096,
        .mem_buffer = nullptr,
        .no_alloc = true,
    };
    derived_ctx_ = ggml_init(params);
    if (!derived_ctx_) return false;

    // RoPE freq_factors：值为 rope_short_factor 自身（长度 = half_D）
    // ggml_rope_ext 内部执行 theta[i] = p * inv_freq[i] / c[i]，
    // 与 minicpm.py::MiniCPMLongRoPE 等价（本配置恒 short_factor、scaling=1.0）
    rope_freq_factors_ = ggml_new_tensor_1d(derived_ctx_, GGML_TYPE_F32, half_D);
    pos_tensor_ = ggml_new_tensor_1d(derived_ctx_, GGML_TYPE_I32, 1);
    pos_seq_tensor_ = ggml_new_tensor_1d(derived_ctx_, GGML_TYPE_I32, L);
    // 单步 flash mask：持久 derived buffer 存储（原因同 base-lm.cpp——图 ctx
    // 输入会被共享 gallocr arena 里其他图的中间量覆写）
    attn_mask_tensor_ = ggml_new_tensor_2d(derived_ctx_, GGML_TYPE_F16, L, 1);

    // KV cache：[D, L, nKV, 1] F16 —— 即 flash_attn_ext 的 K/V 布局
    // [n_embd_k, n_kv, n_head_kv, ne3]，dim1 前缀切片是连续 view。
    // 半精度依据与 base-lm.cpp 同款（原仓 golden 录制 KV 100% F16-exact，
    // fork CPU flash_attn_ext 原生支持 F16 K/V）
    kv_k_.resize(config_.n_layer, nullptr);
    kv_v_.resize(config_.n_layer, nullptr);
    for (int i = 0; i < config_.n_layer; ++i) {
        kv_k_[i] = ggml_new_tensor_4d(derived_ctx_, GGML_TYPE_F16, D, L, nKV, 1);
        kv_v_[i] = ggml_new_tensor_4d(derived_ctx_, GGML_TYPE_F16, D, L, nKV, 1);
        char buf[32];
        std::snprintf(buf, sizeof(buf), "kv_k_%d", i);
        ggml_set_name(kv_k_[i], buf);
        std::snprintf(buf, sizeof(buf), "kv_v_%d", i);
        ggml_set_name(kv_v_[i], buf);
    }

    // DEQ_F32 校验模式：为每个 Q8_0 权重建 F32 反量化副本（同进持久 buffer），
    // alloc 后统一 to_float 填充并替换指针。此时 mul_mat 走 F32×F32，
    // 与 torch 纯 F32 参考对拍可证明连线/语义正确（排除动态量化噪声）。
    std::vector<std::pair<ggml_tensor**, ggml_tensor*>> deq_list;
    if (deq_f32_) {
        auto add = [&](ggml_tensor** slot) {
            if ((*slot)->type == GGML_TYPE_Q8_0) deq_list.emplace_back(slot, *slot);
        };
        for (auto& lw : layers_) {
            add(&lw.q_proj);
            add(&lw.k_proj);
            add(&lw.v_proj);
            add(&lw.o_proj);
            add(&lw.gate_proj);
            add(&lw.up_proj);
            add(&lw.down_proj);
        }
        add(&head_.lm_to_dit_w);
        add(&head_.res_to_dit_w);
        for (auto& [slot, src] : deq_list) {
            ggml_tensor* f = ggml_new_tensor(derived_ctx_, GGML_TYPE_F32, GGML_MAX_DIMS, src->ne);
            char nm[160];
            std::snprintf(nm, sizeof(nm), "deq_%s", ggml_get_name(src));
            ggml_set_name(f, nm);
            *slot = f;  // 先替换；alloc 后回填数据
        }
    }

    // 独立持久 buffer（USAGE_WEIGHTS）：绝不进 gallocr 计算 arena，
    // 下一步 alloc_graph 会复用 arena 内存，cache 放 arena 第二步即读垃圾
    derived_buffer_ = ggml_backend_alloc_ctx_tensors(derived_ctx_, backend.raw_backend());
    if (!derived_buffer_) return false;
    ggml_backend_buffer_set_usage(derived_buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (deq_f32_) {
        const ggml_type_traits* traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
        for (auto& [slot, src] : deq_list) {
            ggml_tensor* dst = *slot;
            traits->to_float(src->data, static_cast<float*>(dst->data), ggml_nelements(src));
            *slot = dst;
        }
        std::fprintf(stderr, "[ResLM] DEQ_F32=1：%zu 个 Q8_0 权重已反量化为 F32（校验模式）\n", deq_list.size());
    }

    if (config_.rope_short_factor.size() != static_cast<size_t>(half_D)) {
        std::fprintf(stderr, "[ResLM] rope_short_factor size=%zu, expected %d\n", config_.rope_short_factor.size(),
                     half_D);
        return false;
    }
    backend.tensor_set(rope_freq_factors_, config_.rope_short_factor.data());

    // positions 初值 0；调用方每步 tensor_set 绝对位置（单步）。
    // 全序列表 0..L-1 静态（prefill position = arange(T)，取前缀 view 即可）
    const int32_t zero = 0;
    backend.tensor_set(pos_tensor_, &zero, 0, sizeof(zero));
    {
        std::vector<int32_t> pos_seq(static_cast<size_t>(L));
        for (int i = 0; i < L; ++i) pos_seq[static_cast<size_t>(i)] = i;
        backend.tensor_set(pos_seq_tensor_, pos_seq.data());
    }

    std::fprintf(stderr, "[ResLM] KV cache: %d 层 × 2 × [64,%d,2,1] F16 = %.1f MB（持久 buffer）\n", config_.n_layer, L,
                 2.0 * config_.n_layer * D * L * nKV * sizeof(ggml_fp16_t) / 1048576.0);

    derived_ready_ = true;
    return true;
}

// =============================================================================
// 图基本块
// =============================================================================

ggml_tensor* ResidualLMModel::rms_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight) const {
    // F16 权重需先上转 F32（ggml 二元算子无 F32+F16 路径）
    ggml_tensor* n = ggml_rms_norm(ctx, x, config_.rms_norm_eps);
    return ggml_mul(ctx, n, to_f32(ctx, weight));
}

ggml_tensor* ResidualLMModel::linear_bias(ggml_context* ctx, ggml_tensor* w, ggml_tensor* b, ggml_tensor* x) const {
    // mul_mat 支持 Q8_0/F16 × F32 → F32；bias (F16) 必须上转
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    return ggml_add(ctx, y, to_f32(ctx, b));
}

ggml_tensor* ResidualLMModel::swiglu_mlp(ggml_context* ctx, ggml_tensor* x, const ResidualLMLayerWeights& lw) const {
    // SwiGLU 融合（GGML_OP_GLU）：与 base-lm 同款，省一次全宽读写
    ggml_tensor* gate = ggml_mul_mat(ctx, lw.gate_proj, x);
    ggml_tensor* up = ggml_mul_mat(ctx, lw.up_proj, x);
    return ggml_mul_mat(ctx, lw.down_proj, ggml_swiglu_split(ctx, gate, up));
}

ggml_tensor* ResidualLMModel::apply_rope(ggml_context* ctx, ggml_tensor* x) const {
    // x: [D, nH/nKV, 1, 1]（seq_len=1 单步）
    // 与 base_lm 同款调用：本配置恒 short_factor（max_pos=32768 ≤ original）、
    // scaling_factor=1.0，attn_factor=1.0
    return ggml_rope_ext(ctx, ggml_cont(ctx, x), pos_tensor_, rope_freq_factors_, config_.head_dim, GGML_ROPE_TYPE_NEOX,
                         config_.original_max_position_embeddings, config_.rope_freq_base,
                         /*freq_scale=*/1.0f,
                         /*ext_factor=*/0.0f,
                         /*attn_factor=*/1.0f,
                         /*beta_fast=*/0.0f,
                         /*beta_slow=*/0.0f);
}

ggml_tensor* ResidualLMModel::attention_step(ggml_context* ctx, ggml_tensor* x, int n_kv_max, ggml_tensor* mask,
                                             const ResidualLMLayerWeights& lw, int layer,
                                             std::vector<ggml_tensor*>& sinks) const {
    const int D = config_.head_dim;
    const int nH = config_.n_heads;
    const int nKV = config_.n_kv_heads;
    const int L = config_.max_length;
    // layer 由调用方显式传入（forward_step 可能使用 step 影子权重集，指针算术
    // &lw - layers_.data() 对影子集不成立——kv_k_[野值] 越界段错误）

    // mul_mat → q:[nH*D, 1], k/v:[nKV*D, 1]（x: [H, 1]）
    ggml_tensor* q = ggml_mul_mat(ctx, lw.q_proj, x);
    ggml_tensor* k = ggml_mul_mat(ctx, lw.k_proj, x);
    ggml_tensor* v = ggml_mul_mat(ctx, lw.v_proj, x);

    // [nH*D, 1] → [D, nH, 1, 1]（col-major 合法 reshape，(d,h) ↔ head=h, dim=d）
    q = ggml_reshape_4d(ctx, q, D, nH, 1, 1);
    k = ggml_reshape_4d(ctx, k, D, nKV, 1, 1);
    v = ggml_reshape_4d(ctx, v, D, nKV, 1, 1);

    // RoPE on q, k（torch 语义：apply_rotary 之后写 cache → post-rope 的 k）
    q = apply_rope(ctx, q);
    k = apply_rope(ctx, k);

    // permute(0,2,1,3)：[D, nH, 1, 1] → [D, 1, nH, 1]，flash_attn_ext 约定布局
    q = ggml_permute(ctx, q, 0, 2, 1, 3);  // [D, 1, nH, 1]
    k = ggml_permute(ctx, k, 0, 2, 1, 3);  // [D, 1, nKV, 1]
    v = ggml_permute(ctx, v, 0, 2, 1, 3);  // [D, 1, nKV, 1]

    // 当前步 K/V 下转 cache 类型（F16）：set_rows 内部走 from_float（F32→F16
    // 标准逐行转换，与旧 cpy 路径同例程）；flash_attn_ext 支持 F32 q ×
    // F16 K/V（与 base-lm.cpp 同款）

    // --- KV cache 写入（set_rows，槽位索引 = pos 运行期张量） ---
    // set_rows 结果是 dst 的 view（数据落持久 cache buffer）；attention 直读
    // 该结果 ⇒ 本步写→读依赖边天然成立，无需旧实现的 kv_sync 排序边（省
    // 6 节点/层）。indices [1] I32：kernel 按 i02 % ne11 广播到全部 nKV head
    // 平面，K/V 分别落入 cache 槽位 pos。
    ggml_tensor* k_store = ggml_set_rows(ctx, kv_k_[layer], k, pos_tensor_);
    ggml_tensor* v_store = ggml_set_rows(ctx, kv_v_[layer], v, pos_tensor_);
    sinks.push_back(k_store);
    sinks.push_back(v_store);

    // --- attention：静态满长 view [0, n_kv_max) + mask 输入 ---
    // 图拓扑与 position 解耦的关键：前缀长度改为构图期常量 n_kv_max，未写槽位
    // 经 mask 输入置 -inf 屏蔽（exp(-inf)=0 精确归零，合法前缀的累加顺序不变，
    // 与旧前缀 view 位精确等价；旧 concat/前缀 view 两代实现的取舍记录见
    // attention_seq 同段注释）。cache 须由调用方 memset 0 初始化（掩码槽位
    // 0×V 累加，遇 Inf/NaN 位型会污染输出）。
    // flash kernel 按 nb 步长索引，支持非连续视图（nb2 跨越未写槽位）。
    const size_t elem = ggml_type_size(kv_k_[layer]->type);
    const size_t nb1 = static_cast<size_t>(D) * elem;            // dim1 (seq) 步长
    const size_t nb2 = static_cast<size_t>(D) * L * elem;        // dim2 (nKV) 步长
    const size_t nb3 = static_cast<size_t>(D) * L * nKV * elem;  // dim3 (B) 步长
    ggml_tensor* k_att = ggml_view_4d(ctx, k_store, D, n_kv_max, nKV, 1, nb1, nb2, nb3, 0);
    ggml_tensor* v_att = ggml_view_4d(ctx, v_store, D, n_kv_max, nKV, 1, nb1, nb2, nb3, 0);

    // GQA：flash_attn_ext 原生支持 nq != nkv（kernel 内 repeat_interleave 语义），
    // **不要**手动 ggml_repeat（平铺规则是 interleaved，头映射会错）
    GGML_ASSERT(nH % nKV == 0);
    GGML_ASSERT(mask != nullptr);
    ggml_tensor* attn =
        ggml_flash_attn_ext(ctx, q, k_att, v_att, mask, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
    // 输出 [D, nH, 1, 1]（col-major）可直接 reshape 到 [nH*D, 1] 喂 o_proj
    attn = ggml_reshape_2d(ctx, attn, nH * D, 1);
    return ggml_mul_mat(ctx, lw.o_proj, attn);  // [H, 1]
}

ggml_tensor* ResidualLMModel::decoder_layer(ggml_context* ctx, ggml_tensor* x, int n_kv_max, ggml_tensor* mask,
                                            const ResidualLMLayerWeights& lw, int layer,
                                            std::vector<ggml_tensor*>& sinks) const {
    ggml_tensor* res = x;
    ggml_tensor* n = rms_norm(ctx, x, lw.input_layernorm);
    ggml_tensor* attn = attention_step(ctx, n, n_kv_max, mask, lw, layer, sinks);
    ggml_tensor* h = ggml_add(ctx, res, attn);

    res = h;
    n = rms_norm(ctx, h, lw.post_attention_layernorm);
    ggml_tensor* mlp = swiglu_mlp(ctx, n, lw);
    return ggml_add(ctx, res, mlp);
}

// =============================================================================
// 全序列前向基本块（阶段⑤' Prompt Prefill，与 base-lm.cpp 逐节点同构）
// =============================================================================

ggml_tensor* ResidualLMModel::apply_rope_seq(ggml_context* ctx, ggml_tensor* x, int seq_len, int n_past) const {
    // x: [D, nH/nKV, seq_len, 1]，pos = pos_seq_tensor_ 的 [n_past, n_past+T)
    // 前缀 view（FeatEncoder 同款多位置模式）
    ggml_tensor* pos = ggml_view_1d(ctx, pos_seq_tensor_, seq_len, static_cast<size_t>(n_past) * sizeof(int32_t));
    return ggml_rope_ext(ctx, ggml_cont(ctx, x), pos, rope_freq_factors_, config_.head_dim, GGML_ROPE_TYPE_NEOX,
                         config_.original_max_position_embeddings, config_.rope_freq_base,
                         /*freq_scale=*/1.0f,
                         /*ext_factor=*/0.0f,
                         /*attn_factor=*/1.0f,
                         /*beta_fast=*/0.0f,
                         /*beta_slow=*/0.0f);
}

ggml_tensor* ResidualLMModel::attention_seq(ggml_context* ctx, ggml_tensor* x, ggml_tensor* causal_mask, int seq_len,
                                            int n_past, const ResidualLMLayerWeights& lw, int layer,
                                            std::vector<ggml_tensor*>& sinks) const {
    const int D = config_.head_dim;
    const int nH = config_.n_heads;
    const int nKV = config_.n_kv_heads;
    const int L = config_.max_length;
    // layer 由调用方显式传入（forward_seq 可能使用影子权重集，指针算术不成立）
    // 分块 prefill（n_past>0）留作后续优化（README 阶段⑤'），本期断言挡住
    VOXCPM_ASSERT(n_past == 0);

    // mul_mat → q:[nH*D, T], k/v:[nKV*D, T]（x: [H, T]）
    ggml_tensor* q = ggml_mul_mat(ctx, lw.q_proj, x);
    ggml_tensor* k = ggml_mul_mat(ctx, lw.k_proj, x);
    ggml_tensor* v = ggml_mul_mat(ctx, lw.v_proj, x);

    // → [D, nH, T, 1] / [D, nKV, T, 1]（col-major 合法 reshape）
    q = ggml_reshape_4d(ctx, q, D, nH, seq_len, 1);
    k = ggml_reshape_4d(ctx, k, D, nKV, seq_len, 1);
    v = ggml_reshape_4d(ctx, v, D, nKV, seq_len, 1);

    // RoPE on q, k（torch 语义：apply_rotary 之后写 cache → post-rope 的 k）
    q = apply_rope_seq(ctx, q, seq_len, n_past);
    k = apply_rope_seq(ctx, k, seq_len, n_past);

    // --- KV cache 批量写入（sink）---
    // 槽位 view 逻辑形状与源 K/V 相同 [D, nKV, T]，nb 步长交换 dim1/dim2 完成
    // 到 cache [D, L, nKV] 的转置落位（上游 MiniCPMKVCache::get_k_batch 同款）：
    // 槽位 (d, h, t) → cache (d, n_past+t, h)。
    // 源 K/V 为图内 F32，cpy 到 F16 槽位自动下转（与 base-lm.cpp 同款）
    const size_t elem = ggml_type_size(kv_k_[layer]->type);
    ggml_tensor* k_slot = ggml_view_4d(ctx, kv_k_[layer], D, nKV, seq_len, 1,
                                       static_cast<size_t>(D) * L * elem,  // nb1 (nKV)
                                       static_cast<size_t>(D) * elem,      // nb2 (seq)
                                       0, static_cast<size_t>(n_past) * D * elem);
    ggml_tensor* v_slot = ggml_view_4d(ctx, kv_v_[layer], D, nKV, seq_len, 1, static_cast<size_t>(D) * L * elem,
                                       static_cast<size_t>(D) * elem, 0, static_cast<size_t>(n_past) * D * elem);
    ggml_tensor* k_write = ggml_cpy(ctx, k, k_slot);
    ggml_tensor* v_write = ggml_cpy(ctx, v, v_slot);
    sinks.push_back(k_write);
    sinks.push_back(v_write);

    // kv_sync（上游同款）：仅分块 prefill（n_past>0，本期断言挡住）需要，
    // n_past==0 时跳过省节点与一次 [H,T] 全宽加法（与 base-lm 同款）
    ggml_tensor* attn_sync = nullptr;
    if (n_past > 0) {
        attn_sync = ggml_scale(
            ctx, ggml_add(ctx, ggml_sum(ctx, ggml_cont(ctx, k_write)), ggml_sum(ctx, ggml_cont(ctx, v_write))), 0.0f);
    }

    // permute(0,2,1,3)：[D, nH, T, 1] → [D, T, nH, 1]，flash_attn_ext 约定布局
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    // GQA：flash_attn_ext 原生支持，**不要**手动 ggml_repeat；
    // causal mask F16 [T, T]（ne = [S_k, S_q]）
    GGML_ASSERT(nH % nKV == 0);
    ggml_tensor* attn =
        ggml_flash_attn_ext(ctx, q, k, v, causal_mask, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
    // 输出 reshape 到 [nH*D, T] 喂 o_proj（FeatEncoder 全序列已验证的同款）
    if (attn_sync != nullptr) {
        attn = ggml_add(ctx, attn, attn_sync);
    }
    attn = ggml_reshape_2d(ctx, attn, nH * D, seq_len);
    return ggml_mul_mat(ctx, lw.o_proj, attn);  // [H, T]
}

ggml_tensor* ResidualLMModel::decoder_layer_seq(ggml_context* ctx, ggml_tensor* x, ggml_tensor* causal_mask,
                                                int seq_len, int n_past, const ResidualLMLayerWeights& lw, int layer,
                                                std::vector<ggml_tensor*>& sinks) const {
    ggml_tensor* res = x;
    ggml_tensor* n = rms_norm(ctx, x, lw.input_layernorm);
    ggml_tensor* attn = attention_seq(ctx, n, causal_mask, seq_len, n_past, lw, layer, sinks);
    ggml_tensor* h = ggml_add(ctx, res, attn);

    res = h;
    n = rms_norm(ctx, h, lw.post_attention_layernorm);
    ggml_tensor* mlp = swiglu_mlp(ctx, n, lw);
    return ggml_add(ctx, res, mlp);
}

// =============================================================================
// forward_step - 单步解码组图（含 mu 拼接）
// =============================================================================

ResidualLMOutputs ResidualLMModel::forward_step(VoxCPMContext& ctx, ggml_tensor* fsq_lm_hidden,
                                                ggml_tensor* input_embed, int n_kv_max) const {
    ggml_context* g = ctx.raw_context();
    ResidualLMOutputs out;

    // flash mask：持久张量的 [n_kv_max, 1] 前缀 view（view_src 挂持久派生
    // 张量，gallocr 跳过分配；nb1 = L 行步长）
    ggml_tensor* mask = ggml_view_2d(g, attn_mask_tensor_, n_kv_max, 1,
                                     static_cast<size_t>(config_.max_length) * ggml_type_size(GGML_TYPE_F16), 0);

    // 与 residual.py::forward_step L120 一致：加法顺序 fsq_lm_hidden + input_embed
    ggml_tensor* x = ggml_add(g, fsq_lm_hidden, input_embed);  // [H, 1] F32
    // 影子权重集（LM decode QC 派生）：未启用时恒用 layers_/head_ 原指针
    const bool use_step = !step_layers_.empty();
    const std::vector<ResidualLMLayerWeights>& lw_set = use_step ? step_layers_ : layers_;
    const ResidualLMHeadWeights& hd = use_step ? step_head_ : head_;
    for (int i = 0; i < config_.n_layer; ++i) {
        x = decoder_layer(g, x, n_kv_max, mask, lw_set[i], i, out.sinks);
    }
    out.residual_hidden = rms_norm(g, x, norm_weight_);

    // mu = lm_to_dit_proj(fsq_lm_hidden) + res_to_dit_proj(residual_hidden)
    // （voxcpm.py L857-859，作用在 fsq 后的 lm_hidden 上 —— 注意不是残差输入）
    ggml_tensor* mu_lm = linear_bias(g, hd.lm_to_dit_w, hd.lm_to_dit_b, fsq_lm_hidden);
    ggml_tensor* mu_res = linear_bias(g, hd.res_to_dit_w, hd.res_to_dit_b, out.residual_hidden);
    out.mu = ggml_add(g, mu_lm, mu_res);

    return out;
}

ggml_tensor* ResidualLMModel::forward_mu(VoxCPMContext& ctx, ggml_tensor* fsq_lm_hidden,
                                         ggml_tensor* residual_hidden) const {
    ggml_context* g = ctx.raw_context();
    // 与 forward_step 尾部完全一致：mu 作用在 fsq 后的 lm_hidden 上
    const ResidualLMHeadWeights& hd = !step_layers_.empty() ? step_head_ : head_;
    ggml_tensor* mu_lm = linear_bias(g, hd.lm_to_dit_w, hd.lm_to_dit_b, fsq_lm_hidden);
    ggml_tensor* mu_res = linear_bias(g, hd.res_to_dit_w, hd.res_to_dit_b, residual_hidden);
    return ggml_add(g, mu_lm, mu_res);
}

ggml_tensor* ResidualLMModel::forward_seq(VoxCPMContext& ctx, ggml_tensor* x, ggml_tensor* causal_mask, int seq_len,
                                          int n_past, std::vector<ggml_tensor*>& sinks) const {
    ggml_context* g = ctx.raw_context();
    VOXCPM_ASSERT(x->ne[0] == config_.hidden_size);
    VOXCPM_ASSERT(x->ne[1] == seq_len);
    VOXCPM_ASSERT(seq_len > 1 && seq_len <= config_.max_length);

    // 影子权重集（QC 派生，prefill 专用）：forward_step 恒用 layers_ 原指针
    const std::vector<ResidualLMLayerWeights>& lw_set = !seq_layers_.empty() ? seq_layers_ : layers_;
    for (int i = 0; i < config_.n_layer; ++i) {
        x = decoder_layer_seq(g, x, causal_mask, seq_len, n_past, lw_set[i], i, sinks);
    }
    return rms_norm(g, x, norm_weight_);  // [H, T] residual_raw
}

// =============================================================================
// ensure_seq_weights - forward_seq 影子权重集（QC，见 seq-qc.h）
// =============================================================================

bool ResidualLMModel::ensure_seq_weights(VoxCPMBackend& backend) {
    if (seq_ctx_ != nullptr) return true;  // 幂等
    if (!store_ || layers_.empty()) return false;

    const SeqQCSpec spec = seq_qc_spec_from_env();
    if (!spec.enable || !seq_qc_model_participates(spec.scope, "lm")) return true;

    // 影子层表：先整表拷贝原指针（norm 等 F16 1D 共享），2D 矩阵槽位由派生回写
    seq_layers_ = layers_;

    std::vector<SeqQCSlot> slots;
    slots.reserve(static_cast<size_t>(config_.n_layer) * 7);
    static const char* kProjs[] = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};
    for (int i = 0; i < config_.n_layer; ++i) {
        const ResidualLMLayerWeights& src = layers_[static_cast<size_t>(i)];
        ResidualLMLayerWeights& sh = seq_layers_[static_cast<size_t>(i)];
        ggml_tensor* const src_ptrs[] = {src.q_proj,    src.k_proj,  src.v_proj,   src.o_proj,
                                         src.gate_proj, src.up_proj, src.down_proj};
        ggml_tensor** sh_ptrs[] = {&sh.q_proj,    &sh.k_proj,  &sh.v_proj,   &sh.o_proj,
                                   &sh.gate_proj, &sh.up_proj, &sh.down_proj};
        for (int p = 0; p < 7; ++p) {
            slots.push_back({kProjs[p], i, src_ptrs[p], sh_ptrs[p]});
        }
    }

    const SeqQCResult r =
        derive_seq_q8_0_shadow(backend, spec.scope, spec.layers, "ResLM", slots, &seq_ctx_, &seq_buffer_);
    if (r.derived == 0) {
        seq_layers_.clear();  // 无影子集：forward_seq 回退 layers_
    }
    return true;
}

size_t ResidualLMModel::release_seq_weights() {
    if (seq_ctx_ == nullptr) return 0;
    const size_t bytes = ggml_backend_buffer_get_size(seq_buffer_);
    ggml_backend_buffer_free(seq_buffer_);
    seq_buffer_ = nullptr;
    ggml_free(seq_ctx_);
    seq_ctx_ = nullptr;
    seq_layers_.clear();  // forward_seq 回退 layers_（forward_step 不读 seq_layers_）
    return bytes;
}

// =============================================================================
// ensure_step_weights - forward_step / forward_mu 影子权重集（LM decode QC）
// =============================================================================

bool ResidualLMModel::ensure_step_weights(VoxCPMBackend& backend) {
    if (step_ctx_ != nullptr) return true;  // 幂等
    if (!store_ || layers_.empty()) return false;

    const LMQCSpec spec = lm_qc_spec_from_env();
    if (!spec.enable) return true;

    // 影子层表 + 影子 head：先整表拷贝原指针，2D 矩阵槽位由派生回写
    step_layers_ = layers_;
    step_head_ = head_;

    std::vector<SeqQCSlot> slots;
    slots.reserve(static_cast<size_t>(config_.n_layer) * 7 + 2);
    static const char* kProjs[] = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};
    for (int i = 0; i < config_.n_layer; ++i) {
        const ResidualLMLayerWeights& src = layers_[static_cast<size_t>(i)];
        ResidualLMLayerWeights& sh = step_layers_[static_cast<size_t>(i)];
        ggml_tensor* const src_ptrs[] = {src.q_proj,    src.k_proj,  src.v_proj,   src.o_proj,
                                         src.gate_proj, src.up_proj, src.down_proj};
        ggml_tensor** sh_ptrs[] = {&sh.q_proj,    &sh.k_proj,  &sh.v_proj,   &sh.o_proj,
                                   &sh.gate_proj, &sh.up_proj, &sh.down_proj};
        for (int p = 0; p < 7; ++p) {
            slots.push_back({kProjs[p], i, src_ptrs[p], sh_ptrs[p]});
        }
    }
    // mu 投影（顶层，layer=-1；首字母 l/r 不落入 attn(q/k/v/o) 与 mlp(g/u/d) 过滤）
    slots.push_back({"lm_to_dit", -1, head_.lm_to_dit_w, &step_head_.lm_to_dit_w});
    slots.push_back({"res_to_dit", -1, head_.res_to_dit_w, &step_head_.res_to_dit_w});

    // cpu_q4 = Q8_0→Q4_0 重量化（GEMV 字节流减半）；cpu_q8 = 直拷 repack 对照
    const SeqQCResult r =
        spec.q4 ? derive_seq_q4_0_shadow(backend, spec.scope, spec.layers, "ResLM", slots, &step_ctx_, &step_buffer_)
                : derive_seq_q8_0_shadow(backend, spec.scope, spec.layers, "ResLM", slots, &step_ctx_, &step_buffer_);
    if (r.derived == 0) {
        step_layers_.clear();  // 无影子集：forward_step/forward_mu 回退原指针
    }
    return true;
}

}  // namespace voxcpm
