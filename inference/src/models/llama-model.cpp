/**
 * @file llama-model.cpp
 * @brief 精简版 llama.cpp src/llama-model.cpp —— 通用 hparams 读取 +
 *        rope scaling 枚举转换
 */

#include "llama-model.h"

#include <cstdio>

#include "llama-model-loader.h"

namespace voxcpm {

// =============================================================================
// rope scaling 枚举 <-> 字符串
// =============================================================================

llama_rope_scaling_type llama_rope_scaling_type_from_string(const std::string& name) {
    if (name == "none") return LLAMA_ROPE_SCALING_TYPE_NONE;
    if (name == "longrope") return LLAMA_ROPE_SCALING_TYPE_LONGROPE;
    std::fprintf(stderr, "[llama_model] 未知 rope scaling type: %s\n", name.c_str());
    return LLAMA_ROPE_SCALING_TYPE_NONE;
}

const char* llama_rope_scaling_type_name(llama_rope_scaling_type type) {
    switch (type) {
        case LLAMA_ROPE_SCALING_TYPE_NONE:
            return "none";
        case LLAMA_ROPE_SCALING_TYPE_LONGROPE:
            return "longrope";
        default:
            return "unknown";
    }
}

// =============================================================================
// llama_model::load_hparams —— 通用键（对应 upstream llama-model.cpp 的
// 通用读取段；arch 专有键在 load_arch_hparams，由 arch 类实现）
// =============================================================================

bool llama_model::load_hparams(llm_tensor_loader& ml) {
    // 必填
    if (!ml.get_key(LLM_KV::CONTEXT_LENGTH, hparams.n_ctx_train)) return false;
    if (!ml.get_key(LLM_KV::EMBEDDING_LENGTH, hparams.n_embd)) return false;
    if (!ml.get_key(LLM_KV::BLOCK_COUNT, hparams.n_layer)) return false;
    if (!ml.get_key(LLM_KV::FEED_FORWARD_LENGTH, hparams.n_ff)) return false;
    if (!ml.get_key(LLM_KV::ATTENTION_HEAD_COUNT, hparams.n_head)) return false;
    if (!ml.get_key(LLM_KV::ROPE_DIMENSION_COUNT, hparams.n_rot)) return false;
    if (!ml.get_key(LLM_KV::ROPE_FREQ_BASE, hparams.rope_freq_base_train)) return false;
    if (!ml.get_key(LLM_KV::MAX_LENGTH, hparams.n_ctx)) return false;

    // 可选（缺失保持默认）
    ml.get_key(LLM_KV::ATTENTION_HEAD_COUNT_KV, hparams.n_head_kv, false);
    ml.get_key(LLM_KV::ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps, false);
    std::string scaling_type;
    if (ml.get_key(LLM_KV::ROPE_SCALING_TYPE, scaling_type, false)) {
        hparams.rope_scaling_type_train = llama_rope_scaling_type_from_string(scaling_type);
    }
    ml.get_key(LLM_KV::ROPE_SCALING_ORIGINAL_CONTEXT_LENGTH, hparams.n_ctx_orig_yarn, false);

    // 派生（upstream llama-model.cpp 同款口径）
    if (hparams.n_head_kv == 0) {
        hparams.n_head_kv = hparams.n_head;  // 非 GQA 缺省
    }
    hparams.n_embd_head_k = hparams.n_rot;
    hparams.n_embd_head_v = hparams.n_rot;

    hparams.update_yarn_attn_factor();
    return true;
}

}  // namespace voxcpm
