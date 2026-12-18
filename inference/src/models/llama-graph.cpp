/**
 * @file llama-graph.cpp
 * @brief 精简版 llama.cpp src/llama-graph.cpp —— llm_graph_context 基本块 +
 *        llama_model_granite step/seq 前向
 *
 * build_* 基本块的数值语义逐行对齐本项目 base-lm.cpp 的已验证实现（静态
 * KV cache sink 写入、前缀 view 零拷贝直读、kv_sync 排序边、swiglu_split、
 * permute(0,2,1,3) flash 约定布局），见各方法注释。
 */

#include "llama-graph.h"

#include <cmath>

#include "ggml.h"
#include "voxcpm/common.h"

namespace voxcpm {

// =============================================================================
// llm_graph_context 基本块
// =============================================================================

ggml_tensor* llm_graph_context::build_norm(ggml_tensor* cur, ggml_tensor* w) const {
    // F16 权重需先上转 F32（ggml 二元算子无 F32+F16 路径）
    ggml_tensor* n = ggml_rms_norm(ctx_, cur, hparams().f_norm_rms_eps);
    return ggml_mul(ctx_, n, to_f32(ctx_, w));
}

ggml_tensor* llm_graph_context::build_rope(ggml_tensor* x) const {
    // x: [n_embd_head, n_head, 1, 1]（seq_len=1 单步）
    // 与 base-lm apply_rope 同款：freq_scale=1、ext_factor=0、
    // attn_factor=yarn_attn_factor（本配置恒 1.0）、beta 0/0
    return ggml_rope_ext(ctx_, ggml_cont(ctx_, x), pos, rope_factors, hparams().n_rot, GGML_ROPE_TYPE_NEOX,
                         hparams().n_ctx_orig_yarn, hparams().rope_freq_base_train,
                         /*freq_scale=*/1.0f,
                         /*ext_factor=*/0.0f,
                         /*attn_factor=*/hparams().yarn_attn_factor,
                         /*beta_fast=*/0.0f,
                         /*beta_slow=*/0.0f);
}

ggml_tensor* llm_graph_context::build_rope(ggml_tensor* x, int seq_len, int n_past) const {
    // x: [n_embd_head, n_head, seq_len, 1]，pos = pos_seq 的 [n_past, n_past+T)
    // 前缀 view（FeatEncoder 同款多位置模式）
    ggml_tensor* p = ggml_view_1d(ctx_, pos, seq_len, static_cast<size_t>(n_past) * sizeof(int32_t));
    return ggml_rope_ext(ctx_, ggml_cont(ctx_, x), p, rope_factors, hparams().n_rot, GGML_ROPE_TYPE_NEOX,
                         hparams().n_ctx_orig_yarn, hparams().rope_freq_base_train,
                         /*freq_scale=*/1.0f,
                         /*ext_factor=*/0.0f,
                         /*attn_factor=*/hparams().yarn_attn_factor,
                         /*beta_fast=*/0.0f,
                         /*beta_slow=*/0.0f);
}

ggml_tensor* llm_graph_context::build_qkv(ggml_tensor* x, const llama_layer& layer, int seq_len, ggml_tensor** q,
                                          ggml_tensor** k, ggml_tensor** v) const {
    const auto& hp = hparams();
    // mul_mat → q:[n_head*D, T], k/v:[n_head_kv*D, T]（x: [H, T]）
    *q = ggml_mul_mat(ctx_, layer.wq, x);
    *k = ggml_mul_mat(ctx_, layer.wk, x);
    *v = ggml_mul_mat(ctx_, layer.wv, x);

    // → [D, n_head, T, 1] / [D, n_head_kv, T, 1]（col-major 合法 reshape，
    // (d,h) ↔ head=h, dim=d）
    *q = ggml_reshape_4d(ctx_, *q, hp.n_embd_head_k, hp.n_head, seq_len, 1);
    *k = ggml_reshape_4d(ctx_, *k, hp.n_embd_head_k, hp.n_head_kv, seq_len, 1);
    *v = ggml_reshape_4d(ctx_, *v, hp.n_embd_head_v, hp.n_head_kv, seq_len, 1);
    return *q;
}

ggml_tensor* llm_graph_context::build_attn_step(ggml_tensor* x, const llama_layer& layer, int n_kv_max) const {
    const auto& hp = hparams();
    const int D = static_cast<int>(hp.n_embd_head_k);
    const int nH = static_cast<int>(hp.n_head);
    const int nKV = static_cast<int>(hp.n_head_kv);
    const int L = static_cast<int>(hp.n_ctx);  // KV cache 静态定长（max_length）
    GGML_ASSERT(kv_k != nullptr && kv_v != nullptr && sinks != nullptr);

    ggml_tensor* q = nullptr;
    ggml_tensor* k = nullptr;
    ggml_tensor* v = nullptr;
    build_qkv(x, layer, /*seq_len=*/1, &q, &k, &v);

    // RoPE on q, k（torch 语义：apply_rotary 之后写 cache → post-rope 的 k）
    q = build_rope(q);
    k = build_rope(k);

    // permute(0,2,1,3)：[D, n_head, 1, 1] → [D, 1, n_head, 1]，flash_attn_ext
    // 约定布局
    q = ggml_permute(ctx_, q, 0, 2, 1, 3);  // [D, 1, nH, 1]
    k = ggml_permute(ctx_, k, 0, 2, 1, 3);  // [D, 1, nKV, 1]
    v = ggml_permute(ctx_, v, 0, 2, 1, 3);  // [D, 1, nKV, 1]

    // --- KV cache 写入（set_rows，槽位索引 = pos 运行期张量） ---
    // set_rows 结果是 dst 的 view（数据落持久 cache buffer）；attention 直读
    // 该结果 ⇒ 本步写→读依赖边天然成立，无需 upstream kv_sync 排序边（较旧
    // 实现省 6 节点/层）。indices [1] I32：kernel 按 i02 % ne11 广播到全部
    // nKV head 平面，K/V 分别落入 cache 槽位 pos。
    ggml_tensor* k_store = ggml_set_rows(ctx_, kv_k, k, pos);
    ggml_tensor* v_store = ggml_set_rows(ctx_, kv_v, v, pos);
    sinks->push_back(k_store);
    sinks->push_back(v_store);

    // --- attention：静态满长 view [0, n_kv_max) + mask 输入 ---
    // 图拓扑与 position 解耦的关键：前缀长度改为构图期常量 n_kv_max，未写槽位
    // 经 mask_step 输入置 -inf 屏蔽（exp(-inf)=0 精确归零，合法前缀的累加
    // 顺序不变，与旧前缀 view 位精确等价）。cache 须由调用方 memset 0 初始化
    // （掩码槽位做 0×V 累加，遇 Inf/NaN 位型会污染输出）。
    // flash kernel 按 nb 步长索引，支持非连续视图（nb2 跨越未写槽位）。
    const size_t elem = ggml_type_size(kv_k->type);
    const size_t nb1 = static_cast<size_t>(D) * elem;            // dim1 (seq) 步长
    const size_t nb2 = static_cast<size_t>(D) * L * elem;        // dim2 (nKV) 步长
    const size_t nb3 = static_cast<size_t>(D) * L * nKV * elem;  // dim3 (B) 步长
    ggml_tensor* k_att = ggml_view_4d(ctx_, k_store, D, n_kv_max, nKV, 1, nb1, nb2, nb3, 0);
    ggml_tensor* v_att = ggml_view_4d(ctx_, v_store, D, n_kv_max, nKV, 1, nb1, nb2, nb3, 0);

    // GQA：flash_attn_ext 原生支持 nq != nkv（kernel 内 repeat_interleave 语义），
    // **不要**手动 ggml_repeat（平铺规则是 interleaved，头映射会错）
    GGML_ASSERT(nH % nKV == 0);
    GGML_ASSERT(mask_step != nullptr);
    ggml_tensor* attn = ggml_flash_attn_ext(ctx_, q, k_att, v_att,
                                            /*mask=*/mask_step, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
    // 输出 [D, nH, 1, 1]（col-major）可直接 reshape 到 [nH*D, 1] 喂 o_proj
    attn = ggml_reshape_2d(ctx_, attn, nH * D, 1);
    return ggml_mul_mat(ctx_, layer.wo, attn);  // [H, 1]
}

ggml_tensor* llm_graph_context::build_attn_seq(ggml_tensor* x, const llama_layer& layer, ggml_tensor* causal_mask,
                                               int seq_len, int n_past) const {
    const auto& hp = hparams();
    const int D = static_cast<int>(hp.n_embd_head_k);
    const int nH = static_cast<int>(hp.n_head);
    const int nKV = static_cast<int>(hp.n_head_kv);
    const int L = static_cast<int>(hp.n_ctx);  // KV cache 静态定长（max_length）
    GGML_ASSERT(kv_k != nullptr && kv_v != nullptr && sinks != nullptr);
    // 分块 prefill（n_past>0：attention 需 concat cache 前缀 + mask/位置偏移）
    // 留作后续优化，本期断言挡住
    VOXCPM_ASSERT(n_past == 0);

    ggml_tensor* q = nullptr;
    ggml_tensor* k = nullptr;
    ggml_tensor* v = nullptr;
    build_qkv(x, layer, seq_len, &q, &k, &v);

    // RoPE on q, k（torch 语义：apply_rotary 之后写 cache → post-rope 的 k）
    q = build_rope(q, seq_len, n_past);
    k = build_rope(k, seq_len, n_past);

    // --- KV cache 批量写入（sink） ---
    // 槽位 view 逻辑形状与源 K/V 相同 [D, nKV, T]（cpy 按逻辑索引逐元素对应），
    // nb 步长交换 dim1/dim2 完成到 cache [D, L, nKV] 的转置落位（上游
    // MiniCPMKVCache::get_k_batch 同款）：槽位 (d, h, t) → cache (d, n_past+t, h)
    const size_t elem = ggml_type_size(kv_k->type);
    ggml_tensor* k_slot = ggml_view_4d(ctx_, kv_k, D, nKV, seq_len, 1,
                                       static_cast<size_t>(D) * L * elem,  // nb1 (nKV)
                                       static_cast<size_t>(D) * elem,      // nb2 (seq)
                                       0, static_cast<size_t>(n_past) * D * elem);
    ggml_tensor* v_slot = ggml_view_4d(ctx_, kv_v, D, nKV, seq_len, 1, static_cast<size_t>(D) * L * elem,
                                       static_cast<size_t>(D) * elem, 0, static_cast<size_t>(n_past) * D * elem);
    ggml_tensor* k_write = ggml_cpy(ctx_, k, k_slot);
    ggml_tensor* v_write = ggml_cpy(ctx_, v, v_slot);
    sinks->push_back(k_write);
    sinks->push_back(v_write);

    // kv_sync（上游同款）：把写入节点与 attention 输出连成数据依赖（×0 不改
    // 数值）。仅分块 prefill（n_past>0，本期断言挡住）需要执行序双保险；
    // n_past==0 时 attention 读图内新鲜 k/v 本无竞争，跳过省 5 节点/层 +
    // 一次 [H,T] 全宽加法
    ggml_tensor* attn_sync = nullptr;
    if (n_past > 0) {
        attn_sync = ggml_scale(
            ctx_, ggml_add(ctx_, ggml_sum(ctx_, ggml_cont(ctx_, k_write)), ggml_sum(ctx_, ggml_cont(ctx_, v_write))),
            0.0f);
    }

    // permute(0,2,1,3)：[D, n_head, T, 1] → [D, T, n_head, 1]，flash_attn_ext
    // 约定布局
    q = ggml_permute(ctx_, q, 0, 2, 1, 3);
    k = ggml_permute(ctx_, k, 0, 2, 1, 3);
    v = ggml_permute(ctx_, v, 0, 2, 1, 3);

    // GQA：flash_attn_ext 原生支持 nq != nkv；causal mask F16 [T, T]
    // （ne = [S_k, S_q]）
    GGML_ASSERT(nH % nKV == 0);
    ggml_tensor* attn =
        ggml_flash_attn_ext(ctx_, q, k, v, causal_mask, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
    if (attn_sync != nullptr) {
        attn = ggml_add(ctx_, attn, attn_sync);
    }
    // 输出 reshape 到 [nH*D, T] 喂 o_proj（FeatEncoder 全序列已验证的同款）
    attn = ggml_reshape_2d(ctx_, attn, nH * D, seq_len);
    return ggml_mul_mat(ctx_, layer.wo, attn);  // [H, T]
}

ggml_tensor* llm_graph_context::build_ffn(ggml_tensor* cur, const llama_layer& layer) const {
    // SwiGLU 融合（GGML_OP_GLU，ggml_swiglu_split）：SiLU(gate)·up 单次遍历，
    // aarch64 下与分步 SILU+MUL 同用 ggml_v_silu/vmulq（bit 级一致），
    // 省一次 [inter,T] 全宽读写与一个节点同步
    ggml_tensor* gate = ggml_mul_mat(ctx_, layer.ffn_gate, cur);
    ggml_tensor* up = ggml_mul_mat(ctx_, layer.ffn_up, cur);
    return ggml_mul_mat(ctx_, layer.ffn_down, ggml_swiglu_split(ctx_, gate, up));
}

// =============================================================================
// llama_model_granite step/seq 前向（slim 移植 granite.cpp graph ctor）
// =============================================================================

ggml_tensor* llama_model_granite::forward_step(ggml_context* ctx, const llama_model& model, const llm_graph_kv& kv,
                                               ggml_tensor* inp, int n_kv_max, std::vector<ggml_tensor*>& sinks) const {
    llm_graph_context gc(ctx, model);
    gc.pos = kv.pos_step;
    gc.mask_step = kv.mask_step;
    gc.kv_k = kv.k[0];  // 逐层换挂
    gc.kv_v = kv.v[0];
    gc.sinks = &sinks;
    const auto& hp = model.hparams;
    const uint32_t n_layer = hp.n_layer;

    ggml_tensor* cur = inp;  // [n_embd, 1] F32
    for (uint32_t il = 0; il < n_layer; ++il) {
        const llama_layer& layer = model.layers[il];
        gc.kv_k = kv.k[il];
        gc.kv_v = kv.v[il];
        // rope factors：静态图不再依赖运行期 position，恒取 short（本配置
        // long==short 且 use_short_factor() 恒 true，与按 position 选择等价；
        // 若未来 checkpoint 引入 long≠short 需重新评估静态化边界）
        gc.rope_factors = model.get_rope_factors(0, static_cast<int>(il));

        // --- attention 分支（upstream build_attention_layer） ---
        ggml_tensor* inp_attn = cur;
        cur = gc.build_norm(cur, layer.attn_norm);
        cur = gc.build_attn_step(cur, layer, n_kv_max);
        if (hp.f_residual_scale) {  // mup 残差缩放；本 checkpoint use_mup=False 跳过
            cur = ggml_scale(ctx, cur, hp.f_residual_scale);
        }
        cur = ggml_add(ctx, inp_attn, cur);

        // --- FFN 分支（upstream build_layer_ffn：norm→ffn→[scale]→add） ---
        ggml_tensor* inp_ffn = cur;
        cur = gc.build_norm(cur, layer.ffn_norm);
        cur = gc.build_ffn(cur, layer);
        if (hp.f_residual_scale) {
            cur = ggml_scale(ctx, cur, hp.f_residual_scale);
        }
        cur = ggml_add(ctx, inp_ffn, cur);
    }

    // 末层 output_norm → t_embd（facade 再拼 FSQ/stop；upstream 继续
    // lm_head → ×1/f_logit_scale → t_logits，TTS 无 lm_head）
    return gc.build_norm(cur, model.output_norm);  // [n_embd, 1] F32
}

ggml_tensor* llama_model_granite::forward_seq(ggml_context* ctx, const llama_model& model, const llm_graph_kv& kv,
                                              ggml_tensor* inp, ggml_tensor* causal_mask, int seq_len, int n_past,
                                              std::vector<ggml_tensor*>& sinks) const {
    llm_graph_context gc(ctx, model);
    gc.pos = kv.pos_seq;  // build_rope(seq) 内取 [n_past, n_past+T) 前缀 view
    gc.kv_k = kv.k[0];
    gc.kv_v = kv.v[0];
    gc.sinks = &sinks;
    const auto& hp = model.hparams;
    const uint32_t n_layer = hp.n_layer;

    ggml_tensor* cur = inp;  // [n_embd, T] F32
    for (uint32_t il = 0; il < n_layer; ++il) {
        const llama_layer& layer = model.layers[il];
        gc.kv_k = kv.k[il];
        gc.kv_v = kv.v[il];
        gc.rope_factors = model.get_rope_factors(static_cast<uint32_t>(n_past + seq_len), static_cast<int>(il));

        ggml_tensor* inp_attn = cur;
        cur = gc.build_norm(cur, layer.attn_norm);
        cur = gc.build_attn_seq(cur, layer, causal_mask, seq_len, n_past);
        if (hp.f_residual_scale) {
            cur = ggml_scale(ctx, cur, hp.f_residual_scale);
        }
        cur = ggml_add(ctx, inp_attn, cur);

        ggml_tensor* inp_ffn = cur;
        cur = gc.build_norm(cur, layer.ffn_norm);
        cur = gc.build_ffn(cur, layer);
        if (hp.f_residual_scale) {
            cur = ggml_scale(ctx, cur, hp.f_residual_scale);
        }
        cur = ggml_add(ctx, inp_ffn, cur);
    }

    return gc.build_norm(cur, model.output_norm);  // [n_embd, T] F32
}

}  // namespace voxcpm
