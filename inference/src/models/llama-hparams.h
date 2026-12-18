/**
 * @file llama-hparams.h
 * @brief 精简版 llama.cpp src/llama-hparams.h —— 仅 MiniCPM4 所需字段
 *
 * 与 upstream 的差异：
 * - upstream 的 n_head()/n_layer() 等是按层数组取值的方法；本项目 checkpoint
 *   所有层同构（MiniCPM4-0.5B 24 层无 SWA/MoE 变体），简化为标量字段
 * - mup 缩放三元组（embedding/residual/logit scale）默认 0 = 不缩放：
 *   本 checkpoint（VoxCPM base_lm）use_mup=False，残差直连
 *   （model-export/lm/minicpm.py::MiniCPMDecoderLayer 注释口径），
 *   llama.cpp 的默认 residual_scale=1.4/sqrt(n_layer) 不适用；
 *   若未来 checkpoint 带 voxcpm_lm_config_{embedding,residual,logit}_scale
 *   键则自动启用（granite graph 已带分支）
 * - yarn_attn_factor 对应 HF MiniCPMLongRoPE 的 scaling_factor
 *   sqrt(1 + log(scale)/log(original))，本配置 max_pos == original 恒 1.0
 */

#ifndef VOXCPM_LLAMA_HPARAMS_H
#define VOXCPM_LLAMA_HPARAMS_H

#include <cmath>
#include <cstdint>

#include "llama-arch.h"

namespace voxcpm {

struct llama_hparams {
    uint32_t n_vocab = 0;
    uint32_t n_ctx_train = 0;    // max_position_embeddings
    uint32_t n_embd = 0;         // hidden_size
    uint32_t n_layer = 0;        // num_hidden_layers
    uint32_t n_head = 0;         // num_attention_heads
    uint32_t n_head_kv = 0;      // num_key_value_heads
    uint32_t n_embd_head_k = 0;  // head_dim
    uint32_t n_embd_head_v = 0;  // head_dim
    uint32_t n_rot = 0;          // rope.dimension_count（本模型 = head_dim，全旋转）
    uint32_t n_ff = 0;           // intermediate_size
    uint32_t n_ctx = 0;          // KV cache 静态定长（max_length，≠ n_ctx_train）

    float f_norm_rms_eps = 0.0f;
    float f_embedding_scale = 0.0f;  // 0 = 关闭（use_mup=False 口径；upstream minicpm 默认 12）
    float f_residual_scale = 0.0f;   // 0 = 关闭（upstream minicpm 默认 1.4/sqrt(n_layer)）
    float f_logit_scale = 0.0f;      // 0 = 关闭
    float f_attention_scale = 0.0f;  // 0 → 1/sqrt(n_embd_head)（upstream 同口径）

    // RoPE：MiniCPM4 longrope
    float rope_freq_base_train = 10000.0f;  // rope_theta
    uint32_t n_ctx_orig_yarn = 0;           // rope.scaling.original_context_length
    enum llama_rope_scaling_type rope_scaling_type_train = LLAMA_ROPE_SCALING_TYPE_NONE;
    enum llama_rope_type rope_type = LLAMA_ROPE_TYPE_NEOX;
    float yarn_attn_factor = 1.0f;  // longrope scaling_factor（=1 时无效果）

    // ---- 访问器（命名与 upstream 一致）----
    uint32_t n_embd_k_gqa() const {
        return n_embd_head_k * n_head_kv;
    }
    uint32_t n_embd_v_gqa() const {
        return n_embd_head_v * n_head_kv;
    }

    bool has_rope() const {
        return rope_type != LLAMA_ROPE_TYPE_NONE;
    }

    // longrope scaling_factor = sqrt(1 + log(n_ctx_train/original)/log(original))
    // （HF MiniCPMLongRoPE.__init__；本配置 n_ctx_train == original → 1.0）
    void update_yarn_attn_factor() {
        if (rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_LONGROPE || n_ctx_orig_yarn == 0 ||
            n_ctx_train <= n_ctx_orig_yarn) {
            yarn_attn_factor = 1.0f;
            return;
        }
        const float scale = float(n_ctx_train) / float(n_ctx_orig_yarn);
        yarn_attn_factor = sqrtf(1.0f + logf(scale) / logf(float(n_ctx_orig_yarn)));
    }
};

}  // namespace voxcpm

#endif  // VOXCPM_LLAMA_HPARAMS_H
