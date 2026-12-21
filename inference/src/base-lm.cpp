/**
 * @file base-lm.cpp
 * @brief VoxCPM Base LM 单步解码（阶段③）+ 全序列前向（阶段⑤' Prefill）实现
 *
 * 逻辑逐行对齐 model-export/lm/lm.py::BaseLMStep.forward_step（本仓导出
 * 实现）与原仓 minicpm4/model.py::forward_step / model.py::forward。
 *
 * 自 ~/code/llama.cpp MiniCPM4 迁移后（见 src/models/）：decoder 主体
 * （24 层 attention/FFN + KV cache 图）由 llama_model_granite::forward_step/
 * forward_seq 构建（llama-graph.cpp，upstream granite graph 的 slim 移植），
 * 权重表由 llama_model_minicpm 装载（minicpm.cpp）。本文件保留：
 * - voxcpm_lm_config_* 配置读取；
 * - FSQ 量化 + stop 头尾巴（TTS 专有，无 lm_head）；
 * - 派生张量（rope 因子 / positions / 48 个 KV cache F16 持久 buffer）；
 * - QC 影子模型（seq-qc 派生）。
 *
 * 关键差异（相对 LocDiT，unified-cfm.cpp）：
 * - 持久 KV cache：48 个 F16 张量 [D, max_length, nKV, B]，独立 backend
 *   buffer；图内经 ggml_cpy 写槽位 view（post-rope 的 k），作为 sink 节点；
 * - attention 的 K/V 直读持久 cache 前缀视图 [0..position]（零拷贝）；cache
 *   view 与写本步槽位的 cpy 间靠 ×0 写入校验和广播加到 q 上建立排序边；
 * - position 是构图期常量（槽位偏移 + 前缀长度），每步重建图；
 * - FSQ 量化用 ggml_map_custom1（rintf 匹配 torch.round 的 half-to-even）。
 */

#include "voxcpm/base-lm.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "models/llama-graph.h"
#include "models/llama-model-loader.h"
#include "models/models.h"
#include "voxcpm/backend.h"
#include "voxcpm/fsq.h"
#include "voxcpm/seq-qc.h"
#include "voxcpm/weight-store.h"

namespace voxcpm {

// =============================================================================
// BaseLMConfig::load_from_store
// =============================================================================

void BaseLMConfig::load_from_store(const VoxCPMWeightStore& s) {
    uint32_t u = 0;
    float f = 0.0f;

    if (s.get_u32("voxcpm_lm_config_hidden_size", u)) hidden_size = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_intermediate_size", u)) intermediate_size = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_num_hidden_layers", u)) n_layer = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_num_attention_heads", u)) n_heads = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_num_key_value_heads", u)) n_kv_heads = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_head_dim", u)) head_dim = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_max_length", u)) max_length = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_max_position_embeddings", u)) max_position_embeddings = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_original_max_position_embeddings", u))
        original_max_position_embeddings = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_fsq_latent_dim", u)) fsq_latent_dim = static_cast<int>(u);
    if (s.get_u32("voxcpm_lm_config_fsq_scale", u)) fsq_scale = static_cast<int>(u);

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
}

// =============================================================================
// FSQ 量化自定义算子（ggml_map_custom1 回调）
// =============================================================================

// round(tanh(x) * scale) / scale：19 电平（-1, -8/9, …, 1），实现见 voxcpm/fsq.h
// （rintf 匹配 torch.round 的 half-to-even；tests/fsq_test.cpp 对同一实现取参考值）。
static void fsq_quant_cb(ggml_tensor* dst, const ggml_tensor* a, int /*ith*/, int /*nth*/, void* userdata) {
    const float scale = *static_cast<const float*>(userdata);
    const float* x = static_cast<const float*>(a->data);
    float* y = static_cast<float*>(dst->data);
    const int64_t n = ggml_nelements(a);
    for (int64_t i = 0; i < n; ++i) {
        y[i] = fsq_quantize(x[i], scale);
    }
}

// =============================================================================
// BaseLMModel - 构造 / 析构 / 权重加载
// =============================================================================

BaseLMModel::BaseLMModel() = default;

BaseLMModel::~BaseLMModel() {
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

// KV 容量运行时压小（VOXCPM_KV_MAX_LEN）：只许压小不许放大；容量不足由
// 编排层既有 die 兜底（prefill 超容量即报错）。派生张量（pos/mask/KV）
// 消费 config_.max_length，图内步长（llama-graph.cpp）消费 hp.n_ctx，
// 注入须双源同时覆盖，交叉校验对覆盖后值仍成立。
static int kv_max_len_override() {
    const char* env = std::getenv("VOXCPM_KV_MAX_LEN");
    return env ? std::atoi(env) : 0;
}

void BaseLMModel::set_kv_capacity(int v) {
    // 编排层自动收缩（= prefill 长度 + AR 帧数上限）：语义与 VOXCPM_KV_MAX_LEN
    // 一致——只许压小不许放大、config_ 与 hp.n_ctx 双源同覆盖；env 人工覆盖
    // 在 load 时先行，此处自然取二者更小值。必须在 ensure_derived_weights
    // 之前调用（KV cache 等派生张量按容量一次性分配，分配后 no-op）。
    //
    // 三实例同覆盖：forward_step/forward_seq 用的 hparams 取自当前生效的模型
    // 实例（step_model_/seq_model_ 影子优先），而 build_attn_step 的 flash
    // K/V view 步长 nb2/nb3 按 hp.n_ctx 计算——若影子实例 n_ctx 未同步（旧
    // 容量 4096），view 步长指向已收缩 KV 张量之外的地址，flash 越界读
    // （SEGV_ACCERR，堆布局侥幸时延迟发作）。env 路径天然无此问题（覆盖
    // 先于 ensure_*_weights 的影子拷贝）；自动收缩在影子派生之后，必须显式
    // 同步。
    if (v <= 0 || derived_ready_ || v >= config_.max_length) return;
    std::fprintf(stderr, "[BaseLM] KV 容量自动收缩：%d → %d（prefill + AR 帧数上限）\n", config_.max_length, v);
    config_.max_length = v;
    for (llama_model_minicpm* m : {model_.get(), seq_model_.get(), step_model_.get()}) {
        if (m) m->hparams.n_ctx = static_cast<uint32_t>(v);
    }
}

bool BaseLMModel::load_from_store(const std::shared_ptr<VoxCPMWeightStore>& store) {
    if (!store || !store->owns_storage()) {
        return false;
    }
    store_ = store;
    config_.load_from_store(*store);
    fsq_scale_f_ = static_cast<float>(config_.fsq_scale);

    // --- base_lm.*：经 llama_model_minicpm（LLM_ARCH_MINICPM）装载 ---
    // 通用 hparams（层数/维度/rope）+ arch 专有（rms_eps/mup 缩放）+ 各层
    // 权重表（LLM_TN unified GGUF 命名 → store 张量指针）
    auto model = std::make_unique<llama_model_minicpm>();
    model->arch = LLM_ARCH_MINICPM;
    llm_tensor_loader ml(*store);
    if (!model->load_hparams(ml)) {
        std::fprintf(stderr, "[BaseLM] llama_model::load_hparams 失败\n");
        return false;
    }
    model->load_arch_hparams(ml);
    model->load_arch_tensors(ml);
    // 必填槽位校验：llm_tensor_loader 对缺失张量只记日志并返回 nullptr（upstream 口径），
    // 此处统一拒绝，避免 nullptr 权重在首次建图时才以 GGML_ASSERT 中止（tests/weight_store_test.cpp）。
    {
        auto require = [](ggml_tensor* t, const std::string& name) {
            if (t != nullptr) return true;
            std::fprintf(stderr, "[BaseLM] 缺失权重: %s\n", name.c_str());
            return false;
        };
        if (!require(model->output_norm, "base_lm.norm.weight")) return false;
        for (uint32_t i = 0; i < model->hparams.n_layer; ++i) {
            const llama_layer& lw = model->layers[i];
            if (!require(lw.attn_norm, "base_lm.layers." + std::to_string(i) + ".input_layernorm.weight") ||
                !require(lw.ffn_norm, "base_lm.layers." + std::to_string(i) + ".post_attention_layernorm.weight") ||
                !require(lw.wq, "base_lm.layers." + std::to_string(i) + ".self_attn.q_proj.weight") ||
                !require(lw.wk, "base_lm.layers." + std::to_string(i) + ".self_attn.k_proj.weight") ||
                !require(lw.wv, "base_lm.layers." + std::to_string(i) + ".self_attn.v_proj.weight") ||
                !require(lw.wo, "base_lm.layers." + std::to_string(i) + ".self_attn.o_proj.weight") ||
                !require(lw.ffn_gate, "base_lm.layers." + std::to_string(i) + ".mlp.gate_proj.weight") ||
                !require(lw.ffn_up, "base_lm.layers." + std::to_string(i) + ".mlp.up_proj.weight") ||
                !require(lw.ffn_down, "base_lm.layers." + std::to_string(i) + ".mlp.down_proj.weight"))
                return false;
        }
    }

    // KV 容量运行时压小：config_ 与 hp.n_ctx 双源同覆盖（下方交叉校验仍成立）
    {
        const int v = kv_max_len_override();
        if (v > 0 && v < config_.max_length) {
            std::fprintf(stderr, "[BaseLM] KV 容量覆盖：%d → %d（VOXCPM_KV_MAX_LEN）\n", config_.max_length, v);
            config_.max_length = v;
            model->hparams.n_ctx = static_cast<uint32_t>(v);
        }
    }

    // config_（facade 配置）与 hparams（graph 用）同键同源，交叉校验防缺键
    // 时两者默认值分叉（如 n_kv_heads 缺键：config 默认 2，hparams 缺省取 n_head）
    const llama_hparams& hp = model->hparams;
    if (config_.hidden_size != static_cast<int>(hp.n_embd) || config_.n_layer != static_cast<int>(hp.n_layer) ||
        config_.n_heads != static_cast<int>(hp.n_head) || config_.n_kv_heads != static_cast<int>(hp.n_head_kv) ||
        config_.head_dim != static_cast<int>(hp.n_rot) || config_.intermediate_size != static_cast<int>(hp.n_ff) ||
        config_.max_length != static_cast<int>(hp.n_ctx) ||
        config_.max_position_embeddings != static_cast<int>(hp.n_ctx_train)) {
        std::fprintf(stderr,
                     "[BaseLM] config 与 llama hparams 不一致："
                     "hidden %d/%u layer %d/%u heads %d/%u kv %d/%u "
                     "head_dim %d/%u ff %d/%u ctx %d/%u train %d/%u\n",
                     config_.hidden_size, hp.n_embd, config_.n_layer, hp.n_layer, config_.n_heads, hp.n_head,
                     config_.n_kv_heads, hp.n_head_kv, config_.head_dim, hp.n_rot, config_.intermediate_size, hp.n_ff,
                     config_.max_length, hp.n_ctx, config_.max_position_embeddings, hp.n_ctx_train);
        return false;
    }

    model_ = std::move(model);

    // --- fsq_layer + stop 头（TTS 专有尾巴，不在 llama arch 内）---
    auto get = [&](const char* name, ggml_tensor** dst) -> bool {
        ggml_tensor* t = store->get_tensor(name);
        if (!t) {
            std::fprintf(stderr, "[BaseLM] 缺失权重: %s\n", name);
            return false;
        }
        *dst = t;
        return true;
    };
    if (!get("fsq_layer.in_proj.weight", &head_.fsq_in_w)) return false;
    if (!get("fsq_layer.in_proj.bias", &head_.fsq_in_b)) return false;
    if (!get("fsq_layer.out_proj.weight", &head_.fsq_out_w)) return false;
    if (!get("fsq_layer.out_proj.bias", &head_.fsq_out_b)) return false;
    if (!get("stop_proj.weight", &head_.stop_proj_w)) return false;
    if (!get("stop_proj.bias", &head_.stop_proj_b)) return false;
    if (!get("stop_head.weight", &head_.stop_head_w)) return false;

    // 校验模式：VOXCPM_BASELM_DEQ_F32=1 → Q8_0 权重反量化为 F32 后再参与
    // mul_mat（激活不再被动态量化），与 torch 纯 F32 参考对拍证明连线正确
    const char* deq_env = std::getenv("VOXCPM_BASELM_DEQ_F32");
    deq_f32_ = deq_env && deq_env[0] != '\0' && std::strcmp(deq_env, "0") != 0;

    return true;
}

// =============================================================================
// ensure_derived_weights - 启动时一次性构建派生张量
// =============================================================================

bool BaseLMModel::ensure_derived_weights(VoxCPMBackend& backend) {
    if (derived_ready_) return true;
    if (!model_) return false;
    llama_model_minicpm& m = *model_;

    const int D = config_.head_dim;
    const int nKV = config_.n_kv_heads;
    const int L = config_.max_length;
    const int half_D = D / 2;

    // 派生 ctx：rope factors（short + long）+ positions（单步 + 全序列表）+
    // 2*n_layer 个 KV cache 张量（DEQ_F32 模式下再 + 每个 Q8_0 权重一个 F32
    // 反量化副本）。副本数按权重实际类型先数后建 ctx（与下方 deq_list 收集
    // 口径一致），硬编码只适配当前 n_layer，换模型变体会 ctx 池溢出 abort
    size_t n_deq = 0;
    if (deq_f32_) {
        auto is_q8 = [](const ggml_tensor* t) { return t != nullptr && t->type == GGML_TYPE_Q8_0; };
        for (const llama_layer& lw : m.layers) {
            n_deq += is_q8(lw.wq) + is_q8(lw.wk) + is_q8(lw.wv) + is_q8(lw.wo) + is_q8(lw.ffn_gate) + is_q8(lw.ffn_up) +
                     is_q8(lw.ffn_down);
        }
        n_deq += is_q8(head_.fsq_in_w) + is_q8(head_.fsq_out_w);
    }
    const size_t n_tensors = 5 + 2u * static_cast<size_t>(config_.n_layer) + n_deq;
    ggml_init_params params = {
        .mem_size = ggml_tensor_overhead() * n_tensors + 4096,
        .mem_buffer = nullptr,
        .no_alloc = true,
    };
    derived_ctx_ = ggml_init(params);
    if (!derived_ctx_) return false;

    // RoPE freq_factors：值为 rope_short/long_factor 自身（长度 = half_D）
    // ggml_rope_ext 内部执行 theta[i] = p * inv_freq[i] / c[i]，
    // 与 minicpm.py::MiniCPMLongRoPE 等价（本配置恒 short_factor、scaling=1.0，
    // long 因子建好备用：n_ctx_seq > n_ctx_orig_yarn 时 model.get_rope_factors
    // 切 long）
    rope_freq_factors_ = ggml_new_tensor_1d(derived_ctx_, GGML_TYPE_F32, half_D);
    rope_long_factors_ = ggml_new_tensor_1d(derived_ctx_, GGML_TYPE_F32, half_D);
    pos_tensor_ = ggml_new_tensor_1d(derived_ctx_, GGML_TYPE_I32, 1);
    pos_seq_tensor_ = ggml_new_tensor_1d(derived_ctx_, GGML_TYPE_I32, L);
    // 单步 flash mask：持久 derived buffer 存储（与 pos_tensor_ 同生命周期）。
    // 不可放调用方图 ctx——共享 gallocr 会把 data==NULL 的输入张量按 arena
    // 分配，其他图的 compute 会覆写其内容（tts.cpp §⑦ 纪律注释）。
    attn_mask_tensor_ = ggml_new_tensor_2d(derived_ctx_, GGML_TYPE_F16, L, 1);

    // KV cache：[D, L, nKV, 1] F16 —— 即 flash_attn_ext 的 K/V 布局
    // [n_embd_k, n_kv, n_head_kv, ne3]，dim1 前缀切片是连续 view。
    // 半精度依据（KV F16 阶段）：fork CPU flash_attn_ext 原生支持 F16 K/V
    // （kv_is_f32_or_f16，K/V 同类型）；原仓 golden 录制 KV 全部值 100%
    // F16-exact（max|·|≈14 → 误差上界 ~7e-3，为在役 Q8_0 权重噪声的 ~7%）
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
    // alloc 后统一 to_float 填充并替换 model.layers 槽位。此时 mul_mat 走
    // F32×F32，与 torch 纯 F32 参考对拍可证明连线/语义正确（排除动态量化噪声）
    std::vector<std::pair<ggml_tensor**, ggml_tensor*>> deq_list;
    if (deq_f32_) {
        auto add = [&](ggml_tensor** slot) {
            if ((*slot)->type == GGML_TYPE_Q8_0) deq_list.emplace_back(slot, *slot);
        };
        for (llama_layer& lw : m.layers) {
            add(&lw.wq);
            add(&lw.wk);
            add(&lw.wv);
            add(&lw.wo);
            add(&lw.ffn_gate);
            add(&lw.ffn_up);
            add(&lw.ffn_down);
        }
        add(&head_.fsq_in_w);
        add(&head_.fsq_out_w);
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
        std::fprintf(stderr, "[BaseLM] DEQ_F32=1：%zu 个 Q8_0 权重已反量化为 F32（校验模式）\n", deq_list.size());
    }

    // rope 因子回填 model.layers（upstream 是 GGUF 张量 blk.N.rope_factors_*，
    // 本项目 unified GGUF 是 KV 数组，在此建好派生张量后挂到 arch 槽位）
    if (config_.rope_short_factor.size() != static_cast<size_t>(half_D)) {
        std::fprintf(stderr, "[BaseLM] rope_short_factor size=%zu, expected %d\n", config_.rope_short_factor.size(),
                     half_D);
        return false;
    }
    if (config_.rope_long_factor.size() != static_cast<size_t>(half_D)) {
        std::fprintf(stderr, "[BaseLM] rope_long_factor size=%zu, expected %d\n", config_.rope_long_factor.size(),
                     half_D);
        return false;
    }
    backend.tensor_set(rope_freq_factors_, config_.rope_short_factor.data());
    backend.tensor_set(rope_long_factors_, config_.rope_long_factor.data());
    for (llama_layer& lw : m.layers) {
        lw.rope_short = rope_freq_factors_;
        lw.rope_long = rope_long_factors_;
    }

    // positions 初值 0；调用方每步 tensor_set 绝对位置（单步）。
    // 全序列表 0..L-1 静态（prefill position = arange(T)，取前缀 view 即可）
    const int32_t zero = 0;
    backend.tensor_set(pos_tensor_, &zero, 0, sizeof(zero));
    {
        std::vector<int32_t> pos_seq(static_cast<size_t>(L));
        for (int i = 0; i < L; ++i) pos_seq[static_cast<size_t>(i)] = i;
        backend.tensor_set(pos_seq_tensor_, pos_seq.data());
    }

    std::fprintf(stderr, "[BaseLM] KV cache: %d 层 × 2 × [64,%d,2,1] F16 = %.1f MB（持久 buffer）\n", config_.n_layer,
                 L, 2.0 * config_.n_layer * D * L * nKV * sizeof(ggml_fp16_t) / 1048576.0);

    derived_ready_ = true;
    return true;
}

// =============================================================================
// FSQ/stop 尾巴（TTS 专有）
// =============================================================================

ggml_tensor* BaseLMModel::linear_bias(ggml_context* ctx, ggml_tensor* w, ggml_tensor* b, ggml_tensor* x) const {
    // mul_mat 支持 Q8_0/F16 × F32 → F32；bias (F16) 必须上转
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    return ggml_add(ctx, y, to_f32(ctx, b));
}

ggml_tensor* BaseLMModel::apply_fsq(ggml_context* ctx, ggml_tensor* raw_hidden) const {
    // fsq_layer：in_proj(+bias) → tanh → round(x*scale)/scale → out_proj(+bias)
    // 量化无现成 ggml op，map_custom1 回调内 tanh+rintf 一次完成
    // （rintf 匹配 torch.round 的 half-to-even；userdata 存活期 = this）
    ggml_tensor* h = linear_bias(ctx, head_.fsq_in_w, head_.fsq_in_b, raw_hidden);
    h = ggml_map_custom1(ctx, h, fsq_quant_cb, /*n_tasks=*/1, const_cast<float*>(&fsq_scale_f_));
    return linear_bias(ctx, head_.fsq_out_w, head_.fsq_out_b, h);
}

// =============================================================================
// forward_step - 单步解码组图（granite graph + FSQ/stop 尾巴）
// =============================================================================

BaseLMOutputs BaseLMModel::forward_step(VoxCPMContext& ctx, ggml_tensor* input_embed, int n_kv_max) const {
    ggml_context* g = ctx.raw_context();
    BaseLMOutputs out;

    // 影子模型（LM decode QC 派生）：未启用时恒用主模型
    const llama_model& m = step_model_ ? *step_model_ : *model_;

    llm_graph_kv kv;
    kv.k = kv_k_;
    kv.v = kv_v_;
    kv.pos_step = pos_tensor_;
    kv.pos_seq = pos_seq_tensor_;
    // mask 取持久张量的 [n_kv_max, 1] 前缀 view（view_src 挂持久派生张量，
    // gallocr 跳过分配；nb1 = L 行步长）
    kv.mask_step = ggml_view_2d(g, attn_mask_tensor_, n_kv_max, 1,
                                static_cast<size_t>(config_.max_length) * ggml_type_size(GGML_TYPE_F16), 0);

    static const llama_model_granite granite;  // 无状态
    ggml_tensor* x = granite.forward_step(g, m, kv, input_embed, n_kv_max,
                                          out.sinks);  // 末层 norm 后 [H, 1]
    out.raw_hidden = x;

    // fsq_hidden：真实量化输出，同时是 stop 头的输入（torch 语义：作用在量化后）
    out.fsq_hidden = apply_fsq(g, x);

    // stop_logits = stop_head(silu(stop_proj(fsq_hidden)))
    ggml_tensor* s = linear_bias(g, head_.stop_proj_w, head_.stop_proj_b, out.fsq_hidden);
    s = ggml_silu(g, s);
    out.stop_logits = ggml_mul_mat(g, head_.stop_head_w, s);  // [2, 1]

    return out;
}

ggml_tensor* BaseLMModel::forward_fsq(VoxCPMContext& ctx, ggml_tensor* raw_hidden) const {
    return apply_fsq(ctx.raw_context(), raw_hidden);
}

// =============================================================================
// forward_seq - 全序列前向组图（阶段⑤' Prompt Prefill，granite graph）
// =============================================================================

ggml_tensor* BaseLMModel::forward_seq(VoxCPMContext& ctx, ggml_tensor* x, ggml_tensor* causal_mask, int seq_len,
                                      int n_past, std::vector<ggml_tensor*>& sinks) const {
    ggml_context* g = ctx.raw_context();
    VOXCPM_ASSERT(x->ne[0] == config_.hidden_size);
    VOXCPM_ASSERT(x->ne[1] == seq_len);
    VOXCPM_ASSERT(seq_len > 1 && seq_len <= config_.max_length);

    // 影子模型（QC 派生，prefill 专用）：forward_step 恒用主模型
    const llama_model& m = seq_model_ ? *seq_model_ : *model_;

    llm_graph_kv kv;
    kv.k = kv_k_;
    kv.v = kv_v_;
    kv.pos_step = pos_tensor_;
    kv.pos_seq = pos_seq_tensor_;

    static const llama_model_granite granite;  // 无状态
    return granite.forward_seq(g, m, kv, x, causal_mask, seq_len, n_past,
                               sinks);  // 末层 norm 后 [H, T] enc_raw
}

// =============================================================================
// QC 影子模型（见 seq-qc.h）
// =============================================================================

// 收集 QC 影子槽位：主模型 → 影子模型的 7 个 2D 矩阵槽位/层（norm 等 F16
// 1D 共享不换）
static std::vector<SeqQCSlot> collect_qc_slots(const llama_model& src_m, llama_model& sh_m, int n_layer) {
    static const char* kProjs[] = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};
    std::vector<SeqQCSlot> slots;
    slots.reserve(static_cast<size_t>(n_layer) * 7);
    for (int i = 0; i < n_layer; ++i) {
        const llama_layer& s = src_m.layers[static_cast<size_t>(i)];
        llama_layer& d = sh_m.layers[static_cast<size_t>(i)];
        ggml_tensor* const src_ptrs[] = {s.wq, s.wk, s.wv, s.wo, s.ffn_gate, s.ffn_up, s.ffn_down};
        ggml_tensor** const sh_ptrs[] = {&d.wq, &d.wk, &d.wv, &d.wo, &d.ffn_gate, &d.ffn_up, &d.ffn_down};
        for (int p = 0; p < 7; ++p) {
            slots.push_back({kProjs[p], i, src_ptrs[p], sh_ptrs[p]});
        }
    }
    return slots;
}

bool BaseLMModel::ensure_seq_weights(VoxCPMBackend& backend) {
    if (seq_model_ || seq_ctx_ != nullptr) return true;  // 幂等
    if (!store_ || !model_) return false;

    const SeqQCSpec spec = seq_qc_spec_from_env();
    if (!spec.enable || !seq_qc_model_participates(spec.scope, "lm")) return true;

    // 影子模型：整表拷贝主模型（norm 等 F16 1D 共享），2D 矩阵槽位由派生回写
    seq_model_ = std::make_unique<llama_model_minicpm>(*model_);

    std::vector<SeqQCSlot> slots = collect_qc_slots(*model_, *seq_model_, config_.n_layer);
    const SeqQCResult r =
        derive_seq_q8_0_shadow(backend, spec.scope, spec.layers, "BaseLM", slots, &seq_ctx_, &seq_buffer_);
    if (r.derived == 0) {
        seq_model_.reset();  // 无影子集：forward_seq 回退主模型
    }
    return true;
}

size_t BaseLMModel::release_seq_weights() {
    if (seq_ctx_ == nullptr) return 0;
    const size_t bytes = ggml_backend_buffer_get_size(seq_buffer_);
    ggml_backend_buffer_free(seq_buffer_);
    seq_buffer_ = nullptr;
    ggml_free(seq_ctx_);
    seq_ctx_ = nullptr;
    seq_model_.reset();  // forward_seq 回退主模型（forward_step 不读 seq_model_）
    return bytes;
}

bool BaseLMModel::ensure_step_weights(VoxCPMBackend& backend) {
    if (step_model_ || step_ctx_ != nullptr) return true;  // 幂等
    if (!store_ || !model_) return false;

    const LMQCSpec spec = lm_qc_spec_from_env();
    if (!spec.enable) return true;

    // 影子模型：整表拷贝主模型（norm 等 F16 1D 共享），2D 矩阵槽位由派生回写
    step_model_ = std::make_unique<llama_model_minicpm>(*model_);

    std::vector<SeqQCSlot> slots = collect_qc_slots(*model_, *step_model_, config_.n_layer);
    // cpu_q4 = Q8_0→Q4_0 重量化（GEMV 字节流减半）；cpu_q8 = 直拷 repack 对照
    const SeqQCResult r =
        spec.q4 ? derive_seq_q4_0_shadow(backend, spec.scope, spec.layers, "BaseLM", slots, &step_ctx_, &step_buffer_)
                : derive_seq_q8_0_shadow(backend, spec.scope, spec.layers, "BaseLM", slots, &step_ctx_, &step_buffer_);
    if (r.derived == 0) {
        step_model_.reset();  // 无影子集：forward_step 回退主模型
    }
    return true;
}

}  // namespace voxcpm
