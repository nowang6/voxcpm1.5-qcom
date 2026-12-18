/**
 * @file llama-model-loader.h
 * @brief 精简版 llama.cpp llama_model_loader —— 以 VoxCPMWeightStore 为后端的
 *        KV/张量读取适配层
 *
 * llama.cpp 的 llama_model_loader 直接读 GGUF 文件并管理 meta ctx/buffer；
 * 本项目权重统一由 VoxCPMWeightStore 装载，故这里只保留
 * ml.get_key(...) / ml.get_tensor(...) 调用形态：
 * - get_key：LLM_KV 键名 → voxcpm_lm_config_* 键映射；required=true 缺失时
 *   打错误日志并返回 false（upstream 为抛异常）
 * - "rope.scaling.type" 为合成键：按 rope_long_factor 数组存在性返回
 *   "longrope"/"none"（unified GGUF 无该标量键）
 * - mup 缩放三元组键（embedding/residual/logit scale）在 unified GGUF 中
 *   缺省，get_key(required=false) 不改动调用方预设的 0（不缩放）
 */

#ifndef VOXCPM_LLAMA_MODEL_LOADER_H
#define VOXCPM_LLAMA_MODEL_LOADER_H

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "llama-arch.h"
#include "voxcpm/weight-store.h"

struct ggml_tensor;

namespace voxcpm {

class llm_tensor_loader {
   public:
    explicit llm_tensor_loader(const VoxCPMWeightStore& store)
        : store_(store) {}

    // ---- KV 读取（llama.cpp ml.get_key 语义）----

    bool get_key(const char* kv, uint32_t& dst, bool required = true) const {
        const std::string key = map_key(kv);
        uint32_t v = 0;
        if (key.empty() || !store_.get_u32(key.c_str(), v)) {
            return fail(kv, required);
        }
        dst = v;
        return true;
    }

    bool get_key(const char* kv, float& dst, bool required = true) const {
        const std::string key = map_key(kv);
        float v = 0.0f;
        if (key.empty() || !store_.get_f32(key.c_str(), v)) {
            return fail(kv, required);
        }
        dst = v;
        return true;
    }

    bool get_key(const char* kv, std::string& dst, bool required = true) const {
        const std::string key = map_key(kv);
        if (key.empty()) {
            // 合成键（如 rope.scaling.type）：直接产出
            if (std::string(kv) == LLM_KV::ROPE_SCALING_TYPE) {
                std::vector<float> tmp;
                dst = store_.get_f32_array("voxcpm_lm_config_rope_long_factor", tmp) && !tmp.empty() ? "longrope"
                                                                                                     : "none";
                return true;
            }
            return fail(kv, required);
        }
        std::string v;
        if (!store_.get_string(key.c_str(), v)) {
            return fail(kv, required);
        }
        dst = v;
        return true;
    }

    // f32 数组（rope 因子）
    bool get_arr(const char* kv, std::vector<float>& dst, bool required = true) const {
        const std::string key = map_key(kv);
        if (key.empty() || !store_.get_f32_array(key.c_str(), dst)) {
            // 兼容 i32 存法
            std::vector<int> tmp;
            if (!key.empty() && store_.get_i32_array(key.c_str(), tmp)) {
                dst.assign(tmp.begin(), tmp.end());
                return true;
            }
            return fail(kv, required);
        }
        return true;
    }

    // ---- 张量读取 ----
    // required 缺失：打日志返回 nullptr（调用方据此 fail）
    ggml_tensor* get_tensor(const std::string& name, bool required = true) const {
        ggml_tensor* t = store_.get_tensor(name.c_str());
        if (!t && required) {
            std::fprintf(stderr, "[llm_loader] 缺失权重: %s\n", name.c_str());
        }
        return t;
    }

    const VoxCPMWeightStore& store() const {
        return store_;
    }

   private:
    // LLM_KV（llama.cpp 命名）→ voxcpm_lm_config_*（unified GGUF 命名）
    static std::string map_key(const char* kv) {
        const std::string k(kv);
        if (k == LLM_KV::CONTEXT_LENGTH) return "voxcpm_lm_config_max_position_embeddings";
        if (k == LLM_KV::EMBEDDING_LENGTH) return "voxcpm_lm_config_hidden_size";
        if (k == LLM_KV::BLOCK_COUNT) return "voxcpm_lm_config_num_hidden_layers";
        if (k == LLM_KV::FEED_FORWARD_LENGTH) return "voxcpm_lm_config_intermediate_size";
        if (k == LLM_KV::ATTENTION_HEAD_COUNT) return "voxcpm_lm_config_num_attention_heads";
        if (k == LLM_KV::ATTENTION_HEAD_COUNT_KV) return "voxcpm_lm_config_num_key_value_heads";
        if (k == LLM_KV::ATTENTION_LAYERNORM_RMS_EPS) return "voxcpm_lm_config_rms_norm_eps";
        if (k == LLM_KV::ROPE_DIMENSION_COUNT) return "voxcpm_lm_config_head_dim";
        if (k == LLM_KV::ROPE_FREQ_BASE) return "voxcpm_lm_config_rope_theta";
        if (k == LLM_KV::ROPE_SCALING_ORIGINAL_CONTEXT_LENGTH)
            return "voxcpm_lm_config_original_max_position_embeddings";
        if (k == LLM_KV::MAX_LENGTH) return "voxcpm_lm_config_max_length";
        if (k == LLM_KV::EMBEDDING_SCALE) return "voxcpm_lm_config_embedding_scale";
        if (k == LLM_KV::RESIDUAL_SCALE) return "voxcpm_lm_config_residual_scale";
        if (k == LLM_KV::LOGIT_SCALE) return "voxcpm_lm_config_logit_scale";
        if (k == LLM_KV::ATTENTION_SCALE) return "voxcpm_lm_config_attention_scale";
        return {};  // 无映射（合成键或未知键）
    }

    bool fail(const char* kv, bool required) const {
        if (required) {
            std::fprintf(stderr, "[llm_loader] 缺失 GGUF 键: %s\n", kv);
        }
        return false;
    }

    const VoxCPMWeightStore& store_;
};

}  // namespace voxcpm

#endif  // VOXCPM_LLAMA_MODEL_LOADER_H
