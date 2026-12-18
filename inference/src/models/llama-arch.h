/**
 * @file llama-arch.h
 * @brief 精简版 llama.cpp src/llama-arch.h —— 仅保留 MiniCPM4（LLM_ARCH_MINICPM）
 *        及 Granite graph 复用所需的定义
 *
 * 从 ~/code/llama.cpp（master @ f172be756）裁剪：
 * - llm_arch 只保留 UNKNOWN / GRANITE / MINICPM（MiniCPM4 在 llama.cpp 中
 *   即 LLM_ARCH_MINICPM，graph 复用 llama_model_granite::graph）
 * - rope 类型/scaling 枚举只保留 NONE / LONGROPE / NEOX
 * - LLM_KV 键与 llama.cpp 同名同字符串，但由 llm_tensor_loader 映射到
 *   voxcpm unified GGUF 的 voxcpm_lm_config_* 键（见 llama-model-loader.h）
 * - LLM_TN 张量名格式化器输出 unified GGUF 命名（base_lm.*），
 *   与 llama.cpp 的 blk.* 命名一一对应
 */

#ifndef VOXCPM_LLAMA_ARCH_H
#define VOXCPM_LLAMA_ARCH_H

#include <string>

namespace voxcpm {

enum llm_arch {
    LLM_ARCH_UNKNOWN,
    LLM_ARCH_GRANITE,
    LLM_ARCH_MINICPM,
};

enum llm_type {
    LLM_TYPE_UNKNOWN,
    LLM_TYPE_0_5B,
    LLM_TYPE_1B,
    LLM_TYPE_2B,
};

// 与 ggml.h GGML_ROPE_TYPE_* 对齐（NORM=1 已废弃，llama.cpp 不再使用）
enum llama_rope_type {
    LLAMA_ROPE_TYPE_NONE = 0,
    LLAMA_ROPE_TYPE_NORM = 1,
    LLAMA_ROPE_TYPE_NEOX = 2,
};

enum llama_rope_scaling_type {
    LLAMA_ROPE_SCALING_TYPE_NONE = 0,
    LLAMA_ROPE_SCALING_TYPE_LONGROPE = 4,
};

// GGUF KV 键名（general.* 前缀省略，与 llama.cpp 字符串一致）；
// 实际读取经 llm_tensor_loader 映射到 voxcpm_lm_config_*
namespace LLM_KV {
inline const char* CONTEXT_LENGTH = "context_length";
inline const char* EMBEDDING_LENGTH = "embedding_length";
inline const char* BLOCK_COUNT = "block_count";
inline const char* FEED_FORWARD_LENGTH = "feed_forward_length";
inline const char* VOCAB_SIZE = "vocab_size";
inline const char* ATTENTION_HEAD_COUNT = "attention.head_count";
inline const char* ATTENTION_HEAD_COUNT_KV = "attention.head_count_kv";
inline const char* ATTENTION_LAYERNORM_RMS_EPS = "attention.layer_norm_rms_eps";
inline const char* ROPE_DIMENSION_COUNT = "rope.dimension_count";
inline const char* ROPE_FREQ_BASE = "rope.freq_base";
inline const char* ROPE_SCALING_TYPE = "rope.scaling.type";
inline const char* ROPE_SCALING_ORIGINAL_CONTEXT_LENGTH = "rope.scaling.original_context_length";
// 本项目专有：KV cache 静态定长（upstream 无此键，ctx 由运行时参数决定）
inline const char* MAX_LENGTH = "max_length";
// MiniCPM 专有（mup 缩放；本 checkpoint use_mup=False，键缺省 = 不缩放）
inline const char* EMBEDDING_SCALE = "embedding_scale";
inline const char* RESIDUAL_SCALE = "residual_scale";
inline const char* LOGIT_SCALE = "logit_scale";
inline const char* ATTENTION_SCALE = "attention_scale";
}  // namespace LLM_KV

// 张量名格式化：输出 voxcpm unified GGUF 命名（对照 llama.cpp blk.* 命名）
class LLM_TN {
   public:
    LLM_TN(llm_arch arch)
        : arch(arch) {}

    std::string operator()(const char* suffix, const char* separator = ".") const {
        return std::string("base_lm") + separator + suffix;
    }
    std::string operator()(const char* suffix, int bid, const char* separator = ".") const {
        return std::string("base_lm.layers.") + std::to_string(bid) + separator + suffix;
    }

    // llama.cpp 调用形式 tn(LLM_TENSOR_ATTN_NORM, "weight", i) 的本项目等价物
    std::string token_embd() const {
        return "base_lm.embed_tokens.weight";
    }
    std::string output_norm() const {
        return "base_lm.norm.weight";
    }
    std::string output() const {
        return "lm_head.weight";
    }  // 通常缺省（TTS 无 lm_head）
    std::string attn_norm(int i) const {
        return (*this)("input_layernorm.weight", i);
    }
    std::string attn_q(int i) const {
        return (*this)("self_attn.q_proj.weight", i);
    }
    std::string attn_k(int i) const {
        return (*this)("self_attn.k_proj.weight", i);
    }
    std::string attn_v(int i) const {
        return (*this)("self_attn.v_proj.weight", i);
    }
    std::string attn_out(int i) const {
        return (*this)("self_attn.o_proj.weight", i);
    }
    std::string ffn_norm(int i) const {
        return (*this)("post_attention_layernorm.weight", i);
    }
    std::string ffn_gate(int i) const {
        return (*this)("mlp.gate_proj.weight", i);
    }
    std::string ffn_up(int i) const {
        return (*this)("mlp.up_proj.weight", i);
    }
    std::string ffn_down(int i) const {
        return (*this)("mlp.down_proj.weight", i);
    }
    std::string rope_factors_long(int i) const {
        return (*this)("rope_factors_long.weight", i);
    }
    std::string rope_factors_short(int i) const {
        return (*this)("rope_factors_short.weight", i);
    }

    llm_arch arch;
};

llama_rope_scaling_type llama_rope_scaling_type_from_string(const std::string& name);
const char* llama_rope_scaling_type_name(llama_rope_scaling_type type);

}  // namespace voxcpm

#endif  // VOXCPM_LLAMA_ARCH_H
