/**
 * @file llama-graph.h
 * @brief 精简版 llama.cpp src/llama-graph.h —— 仅 MiniCPM4/Granite 稠密层
 *        所需的 llm_graph_context
 *
 * 从 ~/code/llama.cpp（master @ f172be756）裁剪：
 * - 只保留 build_norm / build_rope / build_attn / build_ffn 四个基本块
 *   （upstream 有 60+ 个 build_*；本模型是 GQA + LongRoPE + SwiGLU 稠密层）
 * - upstream 的 KV cache 经 cb->get_k_view/cb->get_v_view 回调取视图；本项目
 *   是持久静态 cache（sink 写入 + 前缀 view 零拷贝直读），因此拆出
 *   build_attn_step / build_attn_seq 两个模式（对应 base-lm 已验证实现）
 * - upstream graph 统一处理 batch/seq；本项目只有 B=1、step(T=1)/seq(T>1)
 *   两种入口，由 llama_model_granite::forward_step/forward_seq 驱动
 *
 * 图级输入（KV cache、positions、rope factors）由持有方构建后逐图/逐层
 * 挂到 context 上（upstream 等价物是构造期的 cparams/cb）。
 */

#ifndef VOXCPM_LLAMA_GRAPH_H
#define VOXCPM_LLAMA_GRAPH_H

#include <vector>

#include "../prefill-matmul.h"
#include "llama-model.h"

struct ggml_context;

namespace voxcpm {

// ---- 图级输入绑定（upstream cb 的等价物）----

// KV cache + 位置张量：由 BaseLMModel::ensure_derived_weights 构建，
// 图构建期只读
struct llm_graph_kv {
    std::vector<ggml_tensor*> k;       // n_layer × [n_embd_head_k, L, n_head_kv, 1] F16 持久 cache
    std::vector<ggml_tensor*> v;       // 同上
    ggml_tensor* pos_step = nullptr;   // [1] I32：单步绝对位置（调用方每步 tensor_set）
    ggml_tensor* pos_seq = nullptr;    // [L] I32 = 0..L-1（全序列取 [n_past, n_past+T) 前缀 view）
    ggml_tensor* mask_step = nullptr;  // [n_kv_max, 1] F16：单步 flash mask（0=可见，
                                       // -inf=屏蔽；调用方每步 tensor_set）
};

// ---- llm_graph_context（slim）----

class llm_graph_context {
   public:
    llm_graph_context(ggml_context* ctx, const llama_model& model)
        : ctx_(ctx), model_(model) {}

    const llama_model& model() const {
        return model_;
    }
    const llama_hparams& hparams() const {
        return model_.hparams;
    }
    ggml_context* raw_context() const {
        return ctx_;
    }

    mutable PrefillMatmul projection;
    // ---- 图级参数（每个图/每层前由驱动方设置）----

    // RoPE 位置张量：step = kv.pos_step；seq = pos_seq 的 [n_past, n_past+T) 前缀 view
    ggml_tensor* pos = nullptr;
    // rope factors：model.get_rope_factors(n_ctx_seq, il)（rope_freqs 优先，
    // n_ctx_seq > n_ctx_orig_yarn 用 long，否则 short）
    ggml_tensor* rope_factors = nullptr;
    // 当前层持久 KV cache（[n_embd_head_k/v, L, n_head_kv, 1] F16）
    ggml_tensor* kv_k = nullptr;
    ggml_tensor* kv_v = nullptr;
    // KV 写入 sink 收集（调用方须 build_forward_expand）
    std::vector<ggml_tensor*>* sinks = nullptr;
    // 单步 flash mask 输入（step 模式；seq 模式用 causal_mask 参数）
    ggml_tensor* mask_step = nullptr;

    // ---- 基本块（upstream llm-graph.cpp 同名；数值与 base-lm 已验证实现逐行一致）----

    // RMSNorm + F32 权重上转（upstream build_norm：norm→mul(w)）
    ggml_tensor* build_norm(ggml_tensor* cur, ggml_tensor* w) const;

    // RoPE（NEOX）：x [n_embd_head, n_head, 1, 1]，pos 为单位置张量
    ggml_tensor* build_rope(ggml_tensor* x) const;

    // RoPE（NEOX）：x [n_embd_head, n_head, seq_len, 1]，pos 为 pos_seq 前缀 view
    ggml_tensor* build_rope(ggml_tensor* x, int seq_len, int n_past) const;

    // QKV 投影 + reshape [D, nH/nKV, T, 1]（upstream build_attn 的 qkv 段）
    ggml_tensor* build_qkv(ggml_tensor* x, const llama_layer& layer, int seq_len, ggml_tensor** q, ggml_tensor** k,
                           ggml_tensor** v) const;

    // 单步 attention（T=1，position 无关的静态拓扑）：
    //   post-rope K/V → set_rows 写槽位（槽位索引 = pos 运行期张量，结果 view
    //   即整个 cache，写→读依赖边天然成立）→ flash 直读 cache [0, n_kv_max)
    //   静态满长 view + mask 输入（未写槽位 -inf 屏蔽）→ wo
    ggml_tensor* build_attn_step(ggml_tensor* x, const llama_layer& layer, int n_kv_max) const;

    // 全序列 attention（T>1）：
    //   post-rope K/V 批量 cpy 写槽位（转置落位，sink）→ flash(q, k, v, mask)
    //   （n_past==0 读图内新鲜 k/v，无竞争，跳过 attn_sync）→ wo
    ggml_tensor* build_attn_seq(ggml_tensor* x, const llama_layer& layer, ggml_tensor* causal_mask, int seq_len,
                                int n_past) const;

    // SwiGLU FFN：gate/up → swiglu_split → down（upstream build_ffn SILU+PAR 段）
    ggml_tensor* build_ffn(ggml_tensor* cur, const llama_layer& layer) const;

   private:
    ggml_context* ctx_;
    const llama_model& model_;
};

// ---- granite graph（slim 移植 llama.cpp llama_model_granite::graph）----
//
// upstream graph 结构（dense 路径，逐层）：
//   cur = attn_norm(inp) → build_qkv+rope → build_attn → wo
//   if (f_residual_scale) cur = scale(cur, f_residual_scale)     // mup，本 ckpt 关闭
//   cur = add(inp, cur)
//   inp = cur；cur = ffn_norm(cur) → build_ffn(SILU, PAR)
//   if (f_residual_scale) cur = scale(cur, f_residual_scale)
//   cur = add(inp, cur)
// 末层：output_norm → t_embd（facade 再拼 FSQ/stop；upstream 继续 lm_head
// → ×1/f_logit_scale → t_logits）
struct llama_model_granite {
    // 单步 decode（静态拓扑）：KV 槽位索引取 kv.pos_step（运行期张量），
    // attention 前缀为构图期常量 n_kv_max + kv.mask_step 输入屏蔽；返回末层
    // norm 后 [n_embd, 1] F32
    ggml_tensor* forward_step(ggml_context* ctx, const llama_model& model, const llm_graph_kv& kv, ggml_tensor* inp,
                              int n_kv_max, std::vector<ggml_tensor*>& sinks) const;

    // 全序列 prefill：position = arange(T) 前缀 view（RoPE 多位置），全序列
    // causal mask F16 [T, T]；返回末层 norm 后 [n_embd, T] F32
    ggml_tensor* forward_seq(ggml_context* ctx, const llama_model& model, const llm_graph_kv& kv, ggml_tensor* inp,
                             ggml_tensor* causal_mask, int seq_len, int n_past, std::vector<ggml_tensor*>& sinks) const;
};

}  // namespace voxcpm

#endif  // VOXCPM_LLAMA_GRAPH_H
