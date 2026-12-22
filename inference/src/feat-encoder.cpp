/**
 * @file feat-encoder.cpp
 * @brief FeatEncoder 的 patch 内注意力和 LM 投影。
 *
 * prefill 批量处理多个 patch，AR 单步只处理当前 patch。
 */

#include "voxcpm/feat-encoder.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "feat-matmul.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "p0-options.h"
#include "voxcpm/backend.h"
#include "voxcpm/seq-qc.h"
#include "voxcpm/weight-store.h"

namespace voxcpm {

// =============================================================================
// FeatEncoderConfig::load_from_store
// =============================================================================

void FeatEncoderConfig::load_from_store(const VoxCPMWeightStore& s) {
    uint32_t u = 0;
    float f = 0.0f;

    if (s.get_u32("voxcpm_enc_config_in_dim", u)) in_dim = static_cast<int>(u);
    if (s.get_u32("voxcpm_enc_config_hidden_size", u)) hidden_size = static_cast<int>(u);
    if (s.get_u32("voxcpm_enc_config_intermediate_size", u)) intermediate_size = static_cast<int>(u);
    if (s.get_u32("voxcpm_enc_config_num_hidden_layers", u)) n_layer = static_cast<int>(u);
    if (s.get_u32("voxcpm_enc_config_num_attention_heads", u)) n_heads = static_cast<int>(u);
    if (s.get_u32("voxcpm_enc_config_num_key_value_heads", u)) n_kv_heads = static_cast<int>(u);
    if (s.get_u32("voxcpm_enc_config_head_dim", u)) head_dim = static_cast<int>(u);

    if (s.get_f32("voxcpm_enc_config_rms_norm_eps", f)) rms_norm_eps = f;
    if (s.get_f32("voxcpm_enc_config_rope_theta", f)) rope_freq_base = f;

    // rope_short_factor 是 F32 数组（GGUF 直接 <f4 存储），兼容 i32 存法
    if (!s.get_f32_array("voxcpm_enc_config_rope_short_factor", rope_short_factor)) {
        std::vector<int> tmp;
        if (s.get_i32_array("voxcpm_enc_config_rope_short_factor", tmp)) {
            rope_short_factor.assign(tmp.begin(), tmp.end());
        }
    }
}

// =============================================================================
// FeatEncoderModel - 构造 / 析构 / 权重加载
// =============================================================================

FeatEncoderModel::FeatEncoderModel() = default;

FeatEncoderModel::~FeatEncoderModel() {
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
}

bool FeatEncoderModel::load_from_store(const std::shared_ptr<VoxCPMWeightStore>& store) {
    if (!store || !store->owns_storage()) {
        return false;
    }
    store_ = store;
    config_.load_from_store(*store);

    // 配置自洽性：head_dim 同时决定权重形状（nH*D / nKV*D）与 RoPE 表长度
    // （head_dim/2）。GGUF 缺 key 时 load_from_store 静默保留默认值——在此
    // 拦住"配置与权重不一致只会在运行期炸"的情形。
    if (config_.head_dim <= 0 || config_.head_dim % 2 != 0 || config_.n_heads <= 0 || config_.n_kv_heads <= 0 ||
        config_.n_heads % config_.n_kv_heads != 0 || config_.hidden_size <= 0 ||
        config_.head_dim * config_.n_heads != config_.hidden_size) {
        std::fprintf(stderr,
                     "[FeatEncoder] 配置自洽性校验失败: hidden_size=%d n_heads=%d "
                     "n_kv_heads=%d head_dim=%d\n",
                     config_.hidden_size, config_.n_heads, config_.n_kv_heads, config_.head_dim);
        return false;
    }

    auto get = [&](const char* name, ggml_tensor** dst) -> bool {
        ggml_tensor* t = store->get_tensor(name);
        if (!t) {
            std::fprintf(stderr, "[FeatEncoder] 缺失权重: %s\n", name);
            return false;
        }
        *dst = t;
        return true;
    };
    // 2D 权重形状校验（ggml 列主序：ne[0]=输入维，ne[1]=输出维）
    auto get2d = [&](const char* name, ggml_tensor** dst, int64_t expect_in, int64_t expect_out) -> bool {
        if (!get(name, dst)) return false;
        if ((*dst)->ne[0] != expect_in || (*dst)->ne[1] != expect_out) {
            std::fprintf(stderr,
                         "[FeatEncoder] %s 形状 [%lld, %lld] 与配置期望 [%lld, %lld] 不符"
                         "（GGUF 与 encoder_config 不一致）\n",
                         name, static_cast<long long>((*dst)->ne[0]), static_cast<long long>((*dst)->ne[1]),
                         static_cast<long long>(expect_in), static_cast<long long>(expect_out));
            return false;
        }
        return true;
    };
    // 1D norm/bias 形状校验
    auto get1d = [&](const char* name, ggml_tensor** dst, int64_t expect_n) -> bool {
        if (!get(name, dst)) return false;
        if (ggml_n_dims(*dst) != 1 || (*dst)->ne[0] != expect_n) {
            std::fprintf(stderr, "[FeatEncoder] %s 形状 ne[0]=%lld 与配置期望 [%lld] 不符\n", name,
                         static_cast<long long>((*dst)->ne[0]), static_cast<long long>(expect_n));
            return false;
        }
        return true;
    };

    const int64_t H = config_.hidden_size;
    const int64_t DH = static_cast<int64_t>(config_.head_dim) * config_.n_heads;
    const int64_t DKV = static_cast<int64_t>(config_.head_dim) * config_.n_kv_heads;
    const int64_t I = config_.intermediate_size;

    // 顶层：in_proj（带 bias）+ special_token（4D 原样导出，端侧按
    // expand+cat 语义使用）
    if (!get2d("feat_encoder.in_proj.weight", &weights_.in_proj_weight, config_.in_dim, H)) return false;
    if (!get1d("feat_encoder.in_proj.bias", &weights_.in_proj_bias, H)) return false;
    if (!get("feat_encoder.special_token", &weights_.special_token)) return false;
    if (ggml_nelements(weights_.special_token) != H) {
        std::fprintf(stderr, "[FeatEncoder] special_token numel=%lld 与 hidden_size=%lld 不符\n",
                     static_cast<long long>(ggml_nelements(weights_.special_token)), static_cast<long long>(H));
        return false;
    }

    // n_layer × MiniCPMDecoderLayer
    weights_.layers.assign(config_.n_layer, FeatEncoderLayerWeights{});
    for (int i = 0; i < config_.n_layer; ++i) {
        auto& lw = weights_.layers[i];
        char prefix[96];
        std::snprintf(prefix, sizeof(prefix), "feat_encoder.encoder.layers.%d.", i);
        char buf[160];

        std::snprintf(buf, sizeof(buf), "%sself_attn.q_proj.weight", prefix);
        if (!get2d(buf, &lw.q_proj, H, DH)) return false;
        std::snprintf(buf, sizeof(buf), "%sself_attn.k_proj.weight", prefix);
        if (!get2d(buf, &lw.k_proj, H, DKV)) return false;
        std::snprintf(buf, sizeof(buf), "%sself_attn.v_proj.weight", prefix);
        if (!get2d(buf, &lw.v_proj, H, DKV)) return false;
        std::snprintf(buf, sizeof(buf), "%sself_attn.o_proj.weight", prefix);
        if (!get2d(buf, &lw.o_proj, DH, H)) return false;

        std::snprintf(buf, sizeof(buf), "%sinput_layernorm.weight", prefix);
        if (!get1d(buf, &lw.input_layernorm, H)) return false;
        std::snprintf(buf, sizeof(buf), "%spost_attention_layernorm.weight", prefix);
        if (!get1d(buf, &lw.post_attention_layernorm, H)) return false;

        std::snprintf(buf, sizeof(buf), "%smlp.gate_proj.weight", prefix);
        if (!get2d(buf, &lw.gate_proj, H, I)) return false;
        std::snprintf(buf, sizeof(buf), "%smlp.up_proj.weight", prefix);
        if (!get2d(buf, &lw.up_proj, H, I)) return false;
        std::snprintf(buf, sizeof(buf), "%smlp.down_proj.weight", prefix);
        if (!get2d(buf, &lw.down_proj, I, H)) return false;
    }

    // 末层 norm + enc_to_lm_proj
    if (!get1d("feat_encoder.encoder.norm.weight", &weights_.norm_weight, H)) return false;
    if (!get2d("enc_to_lm_proj.weight", &weights_.enc_to_lm_w, H, H)) return false;
    if (!get1d("enc_to_lm_proj.bias", &weights_.enc_to_lm_b, H)) return false;

    return true;
}

// =============================================================================
// ensure_derived_weights - 启动时一次性构建派生张量
// =============================================================================

bool FeatEncoderModel::ensure_derived_weights(VoxCPMBackend& backend) {
    seq_threads_ = backend.n_threads();
    if (derived_ready_) return true;

    const int half_D = config_.head_dim / 2;
    const int L = config_.max_length;

    // 派生 ctx：2 个 1D 张量 + 安全余量
    ggml_init_params params = {
        .mem_size = ggml_tensor_overhead() * 2 + 4096,
        .mem_buffer = nullptr,
        .no_alloc = true,
    };
    derived_ctx_ = ggml_init(params);
    if (!derived_ctx_) return false;

    // RoPE freq_factors：值为 rope_short_factor 自身（长度 = half_D）
    // ggml_rope_ext 内部执行 theta[i] = p * inv_freq[i] / c[i]，
    // 与 minicpm.py::MiniCPMLongRoPE 等价（本配置恒 short_factor、scaling=1.0）
    rope_freq_factors_ = ggml_new_tensor_1d(derived_ctx_, GGML_TYPE_F32, half_D);
    pos_tensor_ = ggml_new_tensor_1d(derived_ctx_, GGML_TYPE_I32, L);

    // 独立持久 buffer（USAGE_WEIGHTS）：绝不进 gallocr 计算 arena
    derived_buffer_ = ggml_backend_alloc_ctx_tensors(derived_ctx_, backend.raw_backend());
    if (!derived_buffer_) return false;
    ggml_backend_buffer_set_usage(derived_buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (config_.rope_short_factor.size() != static_cast<size_t>(half_D)) {
        std::fprintf(stderr, "[FeatEncoder] rope_short_factor size=%zu, expected %d\n",
                     config_.rope_short_factor.size(), half_D);
        return false;
    }
    backend.tensor_set(rope_freq_factors_, config_.rope_short_factor.data());

    // positions 0..L-1（非因果全序列 attention，每层同用前 P+1 个）
    {
        std::vector<int32_t> pos(static_cast<size_t>(L));
        for (int i = 0; i < L; ++i) pos[static_cast<size_t>(i)] = i;
        backend.tensor_set(pos_tensor_, pos.data());
    }

    derived_ready_ = true;
    return true;
}

// =============================================================================
// 图基本块（与 LocDiT 同构的非因果序列前向）
// =============================================================================

ggml_tensor* FeatEncoderModel::rms_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight) const {
    // F16 权重需先上转 F32（ggml 二元算子无 F32+F16 路径）
    ggml_tensor* n = ggml_rms_norm(ctx, x, config_.rms_norm_eps);
    return ggml_mul(ctx, n, to_f32(ctx, weight));
}

ggml_tensor* FeatEncoderModel::linear_bias(ggml_context* ctx, ggml_tensor* w, ggml_tensor* b, ggml_tensor* x) const {
    // mul_mat 支持 Q8_0 × F32 → F32；bias (F16) 必须上转
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    return ggml_add(ctx, y, to_f32(ctx, b));
}

ggml_tensor* FeatEncoderModel::swiglu_mlp(ggml_context* ctx, ggml_tensor* x, const FeatEncoderLayerWeights& lw,
                                          FeatMatmul& mat) const {
    // SwiGLU 融合（GGML_OP_GLU）：与 base-lm/residual-lm 同款，省一次全宽读写
    // B>1 时 x 是 [H, S, B] 3D：mul_mat 会按 batch 拆成 B 次 [·, S] 微 GEMM，
    // 2D 化为 [H, S*B]（列主序块布局等价，单次大 GEMM）；出参由调用方按需
    // reshape 回 3D
    const bool is_3d = ggml_n_dims(x) >= 3;
    ggml_tensor* x2 = is_3d ? ggml_reshape_2d(ctx, x, x->ne[0], x->ne[1] * x->ne[2]) : x;
    ggml_tensor* gate = mat.project(ctx, lw.gate_proj, x2);
    ggml_tensor* up = mat.project(ctx, lw.up_proj, x2);
    ggml_tensor* h = ggml_swiglu_split(ctx, gate, up);
    if (is_3d) {
        // h 首维是 inter（与 x 的 H 不同），batch 维结构沿用 x 的 ne[1]/ne[2]
        h = ggml_reshape_3d(ctx, h, h->ne[0], x->ne[1], x->ne[2]);
    }
    return mat.project(ctx, lw.down_proj, h);
}

ggml_tensor* FeatEncoderModel::apply_rope(ggml_context* ctx, ggml_tensor* x, int seq_len) const {
    // x: [D, nH/nKV, seq_len, B]（要求 ne[2] == seq_len）
    // pos = pos_tensor_ 前 seq_len 个（0..seq_len-1，构图期静态）
    const int D = config_.head_dim;
    ggml_tensor* pos = ggml_view_1d(ctx, pos_tensor_, seq_len, 0);

    return ggml_rope_ext(ctx, ggml_cont(ctx, x), pos, rope_freq_factors_, D, GGML_ROPE_TYPE_NEOX,
                         config_.rope_original_max, config_.rope_freq_base,
                         /*freq_scale=*/1.0f,
                         /*ext_factor=*/0.0f,
                         /*attn_factor=*/1.0f,
                         /*beta_fast=*/0.0f,
                         /*beta_slow=*/0.0f);
}

ggml_tensor* FeatEncoderModel::gqa_attention(ggml_context* ctx, ggml_tensor* x, int seq_len,
                                             const FeatEncoderLayerWeights& lw, FeatMatmul& mat) const {
    const int D = config_.head_dim;
    const int nH = config_.n_heads;
    const int nKV = config_.n_kv_heads;

    // x: [H, S, B]（3D，列主序）
    const int B = static_cast<int>(x->ne[2]);

    // mul_mat → q:[nH*D, S, B], k/v:[nKV*D, S, B]
    // 2D 化（[H, S*B] 列主序块布局等价）：3D src1 会被 mul_mat 按 batch 拆成
    // B 次 [·, S] 微 GEMM，单次大 GEMM 才能吃满算力（prefill B=130 时的关键）
    ggml_tensor* x2 = ggml_reshape_2d(ctx, x, x->ne[0], x->ne[1] * B);
    ggml_tensor* q = mat.project(ctx, lw.q_proj, x2);
    ggml_tensor* k = mat.project(ctx, lw.k_proj, x2);
    ggml_tensor* v = mat.project(ctx, lw.v_proj, x2);

    // [nH*D, S, B] → [D, nH, S, B]（col-major 合法 reshape，(d,h) ↔ head=h）
    q = ggml_reshape_4d(ctx, q, D, nH, seq_len, B);
    k = ggml_reshape_4d(ctx, k, D, nKV, seq_len, B);
    v = ggml_reshape_4d(ctx, v, D, nKV, seq_len, B);

    // RoPE on q, k（要求 ne[2] == seq_len）
    q = apply_rope(ctx, q, seq_len);
    k = apply_rope(ctx, k, seq_len);

    // permute(0, 2, 1, 3)：[D, nH, S, B] → [D, S, nH, B]，flash_attn_ext 约定
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    // GQA：flash_attn_ext 原生支持 nq != nkv（kernel 内 repeat_interleave 语义），
    // **不要**手动 ggml_repeat（平铺规则是 interleaved，头映射会错）
    GGML_ASSERT(nH % nKV == 0);

    // 非因果全序列 SDPA（无 mask，与 LocDiT decoder 一致）
    // 输出 [D, nH, S, B] 可直接 reshape 到 [nH*D, S, B] 喂 o_proj（同 LocDiT 推导）
    ggml_tensor* attn =
        ggml_flash_attn_ext(ctx, q, k, v, /*mask=*/nullptr, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
    attn = ggml_reshape_3d(ctx, attn, nH * D, seq_len, B);
    // o_proj 同 q/k/v 的 2D 化（单次大 GEMM），出参 reshape 回 [H, S, B]
    attn = ggml_reshape_2d(ctx, attn, nH * D, seq_len * B);
    attn = mat.project(ctx, lw.o_proj, attn);  // [H, S*B]
    return ggml_reshape_3d(ctx, attn, config_.hidden_size, seq_len, B);
}

ggml_tensor* FeatEncoderModel::decoder_layer(ggml_context* ctx, ggml_tensor* x, int seq_len,
                                             const FeatEncoderLayerWeights& lw, FeatMatmul& mat) const {
    ggml_tensor* res = x;
    ggml_tensor* n = rms_norm(ctx, x, lw.input_layernorm);
    ggml_tensor* attn = gqa_attention(ctx, n, seq_len, lw, mat);
    ggml_tensor* h = ggml_add(ctx, res, attn);

    res = h;
    n = rms_norm(ctx, h, lw.post_attention_layernorm);
    ggml_tensor* mlp = swiglu_mlp(ctx, n, lw, mat);
    return ggml_add(ctx, res, mlp);
}

// =============================================================================
// forward_step - 单步前向组图
// =============================================================================

FeatEncoderOutputs FeatEncoderModel::forward_step(VoxCPMContext& vctx, ggml_tensor* pred_feat, bool sequence,
                                                  int original_length) const {
    ggml_context* ctx = vctx.raw_context();
    VOXCPM_ASSERT(pred_feat != nullptr);
    VOXCPM_ASSERT(pred_feat->ne[0] == config_.in_dim);
    VOXCPM_ASSERT(ggml_n_dims(pred_feat) >= 2);

    const int P = static_cast<int>(pred_feat->ne[1]);  // patch 内帧数（AR 单步=4）
    const int S = P + 1;                               // 拼 special_token 后序列长
    const int H = config_.hidden_size;
    const int B = static_cast<int>(std::max<int64_t>(1, pred_feat->ne[2]));
    VOXCPM_ASSERT(S <= config_.max_length);

    const bool use_seq = sequence && !seq_layers_.empty();

    // in_proj：pred_feat [D, P]（= torch [P, D] 行主序）→ [H, P] + bias
    // torch 语义 in_proj(x) 作用在最后一维 D 上；列主序下即 mul_mat(W[H,D], x)
    // B>1 时 pred_feat 是 [D, P, B] 3D：同 q/k/v 的 2D 化（单次大 GEMM）
    ggml_tensor* pred2 = ggml_reshape_2d(ctx, pred_feat, pred_feat->ne[0], pred_feat->ne[1] * B);
    // 两端投影列数与主干不同，仅在归约发生变化时补齐投影输入。
    auto project = [&](ggml_tensor* input, ggml_tensor* src, ggml_tensor* shadow, int scale) {
        int cols = B * scale, prefix = 0;
        if (original_length > B && ggml_get_type_traits_cpu(src->type)->nrows == 2) {
            int delta = (original_length - B) * scale;
            if (!seq_suffix_matches(src->ne[1], cols + delta, cols, seq_threads_)) prefix = delta;
        }
        if (prefix) input = ggml_pad_ext(ctx, input, 0, 0, prefix, 0, 0, 0, 0, 0);
        const bool packed =
            use_seq && (!repack_only_ || seq_all_paired(src->ne[1], cols + prefix, seq_threads_)) && shadow != src;
        if (sequence && repack_only_)
            std::fprintf(stderr, "[FeatEnc] %s cols=%d pad=%d packed=%d\n", src->name, cols, prefix, packed);
        auto* y = ggml_mul_mat(ctx, packed ? shadow : src, input);
        return prefix ? ggml_view_2d(ctx, y, y->ne[0], cols, y->nb[1], prefix * y->nb[1]) : y;
    };
    ggml_tensor* x = ggml_add(ctx, project(pred2, weights_.in_proj_weight, seq_in_proj_w_, P),
                              to_f32(ctx, weights_.in_proj_bias));  // [H, P*B]
    x = ggml_reshape_3d(ctx, x, H, P, B);                           // [H, P, B]

    // patch 内最前拼 special_token（expand(B,T,1,-1) 的列主序等价：
    // [hidden,1,1,1] → reshape_2d [H,1] 后沿 seq 维 concat；B>1 时先沿 batch
    // 维 repeat 广播——ggml_concat 要求两侧 ne[2] 一致，且每个 batch 都要
    // 拼自己的 special token，与 Python expand(B,T,1,-1) 语义一致）
    ggml_tensor* cls = ggml_reshape_2d(ctx, to_f32(ctx, weights_.special_token), H, 1);
    if (B > 1) {
        cls = ggml_repeat(ctx, cls, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 1, B));
    }
    x = ggml_concat(ctx, cls, x, /*dim=*/1);  // [H, P+1, B]
    x = ggml_reshape_3d(ctx, x, H, S, B);     // (B*T, P+1, C) 展开

    const bool use_layers = use_seq && (!repack_only_ || seq_layer_paired(config_, S * B, seq_threads_));
    if (sequence && repack_only_)
        std::fprintf(stderr, "[FeatEnc] columns=%d repack_only=%s down=%s\n", S * B,
                     !use_seq     ? "unavailable"
                     : use_layers ? "paired"
                                  : "fallback-reduction",
                     S % 2 ? "fallback-reduction" : "paired");
    FeatMatmul mat{!sequence && B == 1 && S == 5 && p0_enabled("VOXCPM_FEAT_MATMUL5")};
    // 各层均在 patch 内执行非因果注意力
    for (int i = 0; i < config_.n_layer; ++i) {
        auto layer = use_layers ? seq_layers_[i] : weights_.layers[i];
        // down 的激活是 [K,S,B]，ggml 按 S 判断单双行。
        if (repack_only_ && S % 2) layer.down_proj = weights_.layers[i].down_proj;
        x = decoder_layer(ctx, x, S, layer, mat);
    }
    if (mat.enabled) std::fprintf(stderr, "[FeatEnc] matmul5 q8=%d packs=%d\n", mat.hits, mat.packs);
    x = rms_norm(ctx, x, weights_.norm_weight);  // [H, S, B]

    // 取 position 0（special token 位）：B==1 → [H]（历史契约）；B>1 →
    // [H, B] 跨步视图（各 batch 的 CLS 位间隔 nb[2] = H*S*4B）
    FeatEncoderOutputs out;
    out.feat_hidden = (B == 1) ? ggml_view_1d(ctx, x, H, 0) : ggml_view_2d(ctx, x, H, B, x->nb[2], 0);

    // curr_embed = enc_to_lm_proj(feat_hidden)
    // B>1 时 feat_hidden 是跨步视图（nb1 = H*S*4B，行非连续）：REPACK I8MM
    // GEMM 的 src1 量化要求行连续，cont 一份（[H,B] ~0.5MB，prefill 一次性
    // 开销可忽略；plain Q8_0 路径不受影响但共用同一节点无碍）
    ggml_tensor* feat_hidden_in = (B > 1) ? ggml_cont(ctx, out.feat_hidden) : out.feat_hidden;
    out.curr_embed = ggml_add(ctx, project(feat_hidden_in, weights_.enc_to_lm_w, seq_enc_to_lm_w_, 1),
                              to_f32(ctx, weights_.enc_to_lm_b));  // [H, B]
    return out;
}

// =============================================================================
// ensure_seq_weights - prefill（B>1）影子权重集（QC，见 seq-qc.h）
// =============================================================================

bool FeatEncoderModel::suffix_matches(int full_columns, int suffix_columns) const {
    return seq_check_projections(
        config_, [&](int m) { return seq_suffix_matches(m, full_columns, suffix_columns, seq_threads_); });
}

bool FeatEncoderModel::ensure_seq_weights(VoxCPMBackend& backend) {
    seq_threads_ = backend.n_threads();
    if (seq_ctx_ != nullptr) return true;  // 幂等
    if (!store_ || weights_.layers.empty()) return false;

    const SeqQCSpec spec = seq_qc_spec_from_env();
    repack_only_ = spec.repack_only;
    if (!spec.enable) return true;
    // enc 参与 scope：all / enc（attn / mlp / no_enc 均不含 enc 模型）
    if (!seq_qc_model_participates(spec.scope, "enc")) return true;

    // 影子层表：norm/bias 等共享原指针，2D Q8_0 矩阵由派生回写
    seq_layers_ = weights_.layers;
    seq_in_proj_w_ = weights_.in_proj_weight;
    seq_enc_to_lm_w_ = weights_.enc_to_lm_w;

    std::vector<SeqQCSlot> slots;
    slots.reserve(2 + static_cast<size_t>(config_.n_layer) * 7);
    slots.push_back({"in_proj", -1, weights_.in_proj_weight, &seq_in_proj_w_});
    static const char* kProjs[] = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};
    for (int i = 0; i < config_.n_layer; ++i) {
        const FeatEncoderLayerWeights& src = weights_.layers[static_cast<size_t>(i)];
        FeatEncoderLayerWeights& sh = seq_layers_[static_cast<size_t>(i)];
        ggml_tensor* const src_ptrs[] = {src.q_proj,    src.k_proj,  src.v_proj,   src.o_proj,
                                         src.gate_proj, src.up_proj, src.down_proj};
        ggml_tensor** sh_ptrs[] = {&sh.q_proj,    &sh.k_proj,  &sh.v_proj,   &sh.o_proj,
                                   &sh.gate_proj, &sh.up_proj, &sh.down_proj};
        for (int p = 0; p < 7; ++p) {
            slots.push_back({kProjs[p], i, src_ptrs[p], sh_ptrs[p]});
        }
    }
    slots.push_back({"enc_to_lm", -1, weights_.enc_to_lm_w, &seq_enc_to_lm_w_});

    const SeqQCResult r = derive_seq_q8_0_shadow(backend, /*scope=*/"all", spec.layers, "FeatEnc", slots, &seq_ctx_,
                                                 &seq_buffer_, spec.repack_only);
    if (r.derived == 0) {
        seq_layers_.clear();  // 无影子集：B>1 回退 weights_
        seq_in_proj_w_ = nullptr;
        seq_enc_to_lm_w_ = nullptr;
    }
    return true;
}

size_t FeatEncoderModel::release_seq_weights() {
    if (seq_ctx_ == nullptr) return 0;
    const size_t bytes = ggml_backend_buffer_get_size(seq_buffer_);
    ggml_backend_buffer_free(seq_buffer_);
    seq_buffer_ = nullptr;
    ggml_free(seq_ctx_);
    seq_ctx_ = nullptr;
    // 只清 seq_*：B>1（prefill）与 B==1（AR ⑤）均回退 weights_ 原权重
    seq_layers_.clear();
    seq_in_proj_w_ = nullptr;
    seq_enc_to_lm_w_ = nullptr;
    return bytes;
}

}  // namespace voxcpm
