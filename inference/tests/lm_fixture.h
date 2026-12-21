/**
 * @file lm_fixture.h
 * @brief 可被 BaseLMModel::load_from_store 接受的最小 GGUF 夹具（GQA 小模型）
 *
 * 模型参数从夹具传入：hidden=128、4 个查询头、2 个 KV 头、head_dim 32、1 层、KV 容量 32。
 * 满足 flash_attn_ext 约束（q/k 同 head_dim、F16 KV、查询头数 > KV 头数），F32 权重，
 * 每个张量可单独覆盖（单位投影、常量等）或删除（缺失权重路径）。通用运行时仍从 GGUF 读取。
 */

#ifndef VOXCPM_TEST_LM_FIXTURE_H
#define VOXCPM_TEST_LM_FIXTURE_H

#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "fixtures.h"

namespace vt {

struct SmallLmConfig {
    int hidden = 128;
    int n_head = 4;
    int n_kv_head = 2;
    int head_dim = 32;
    int n_layer = 1;
    int intermediate = 256;
    int max_length = 32;
    int max_position_embeddings = 32;
    int fsq_latent = 32;
    int fsq_scale = 9;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    unsigned seed = 1;
};

class SmallLmGguf {
   public:
    explicit SmallLmGguf(SmallLmConfig cfg = {})
        : cfg_(cfg) {}

    // 张量名 → ggml ne（ne[0] 最快）；与 LLM_TN / base-lm.cpp 的命名一致
    std::vector<int64_t> shape_of(const std::string& name) const {
        const int H = cfg_.hidden, I = cfg_.intermediate, L = cfg_.fsq_latent;
        const int nH = cfg_.n_head * cfg_.head_dim, nKV = cfg_.n_kv_head * cfg_.head_dim;
        const std::string layer = "base_lm.layers.0.";
        if (name == layer + "input_layernorm.weight" || name == layer + "post_attention_layernorm.weight" ||
            name == "base_lm.norm.weight")
            return {H};
        if (name == layer + "self_attn.q_proj.weight") return {H, nH};
        if (name == layer + "self_attn.k_proj.weight" || name == layer + "self_attn.v_proj.weight") return {H, nKV};
        if (name == layer + "self_attn.o_proj.weight") return {nH, H};
        if (name == layer + "mlp.gate_proj.weight" || name == layer + "mlp.up_proj.weight") return {H, I};
        if (name == layer + "mlp.down_proj.weight") return {I, H};
        if (name == "fsq_layer.in_proj.weight") return {H, L};
        if (name == "fsq_layer.in_proj.bias") return {L};
        if (name == "fsq_layer.out_proj.weight") return {L, H};
        if (name == "fsq_layer.out_proj.bias" || name == "stop_proj.bias") return {H};
        if (name == "stop_proj.weight") return {H, H};
        if (name == "stop_head.weight") return {H, 2};
        return {};
    }

    std::vector<std::string> tensor_names() const {
        std::vector<std::string> names;
        for (const char* suffix :
             {"input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
              "self_attn.o_proj.weight", "post_attention_layernorm.weight", "mlp.gate_proj.weight",
              "mlp.up_proj.weight", "mlp.down_proj.weight"})
            names.push_back(std::string("base_lm.layers.0.") + suffix);
        names.push_back("base_lm.norm.weight");
        for (const char* n : {"fsq_layer.in_proj.weight", "fsq_layer.in_proj.bias", "fsq_layer.out_proj.weight",
                              "fsq_layer.out_proj.bias", "stop_proj.weight", "stop_proj.bias", "stop_head.weight"})
            names.push_back(n);
        return names;
    }

    // 覆盖某个张量的 F32 数据（行主序、ne[0] 最快）；首次访问时按形状分配并用 LCG 填充随机值。
    std::vector<float>& weights(const std::string& name) {
        auto it = overrides_.find(name);
        if (it != overrides_.end()) return it->second;
        std::vector<float> w = random_fill(name);
        return overrides_.emplace(name, std::move(w)).first->second;
    }
    void drop_tensor(const std::string& name) {
        dropped_.insert(name);
    }
    // 覆盖配置键（制造 config 与 hparams 交叉校验失败等路径）
    void override_u32(const std::string& key, uint32_t value) {
        kv_overrides_[key] = value;
    }
    // 省略某个配置键（必填键缺失路径）
    void drop_key(const std::string& key) {
        dropped_keys_.insert(key);
    }

    std::string write(vt::TempDir& dir, const std::string& name = "small-lm.gguf") {
        vt::GgufWriter w;
        const int half = cfg_.head_dim / 2;
        auto u32 = [&](const char* k, uint32_t v) {
            if (dropped_keys_.count(k)) return;
            auto it = kv_overrides_.find(k);
            w.u32(k, it != kv_overrides_.end() ? it->second : v);
        };
        u32("voxcpm_lm_config_hidden_size", cfg_.hidden);
        u32("voxcpm_lm_config_intermediate_size", cfg_.intermediate);
        u32("voxcpm_lm_config_num_hidden_layers", cfg_.n_layer);
        u32("voxcpm_lm_config_num_attention_heads", cfg_.n_head);
        u32("voxcpm_lm_config_num_key_value_heads", cfg_.n_kv_head);
        u32("voxcpm_lm_config_head_dim", cfg_.head_dim);
        u32("voxcpm_lm_config_max_length", cfg_.max_length);
        u32("voxcpm_lm_config_max_position_embeddings", cfg_.max_position_embeddings);
        u32("voxcpm_lm_config_original_max_position_embeddings", cfg_.max_position_embeddings);
        u32("voxcpm_lm_config_fsq_latent_dim", cfg_.fsq_latent);
        u32("voxcpm_lm_config_fsq_scale", cfg_.fsq_scale);
        w.f32("voxcpm_lm_config_rms_norm_eps", cfg_.rms_eps);
        w.f32("voxcpm_lm_config_rope_theta", cfg_.rope_theta);
        std::vector<float> factor;
        for (int i = 0; i < half; ++i) factor.push_back(1.0f + 0.01f * i);
        w.f32_array("voxcpm_lm_config_rope_short_factor", factor);
        w.f32_array("voxcpm_lm_config_rope_long_factor", factor);
        for (const auto& name : tensor_names()) {
            if (dropped_.count(name)) continue;
            auto it = overrides_.find(name);
            std::vector<float> data = it != overrides_.end() ? it->second : random_fill(name);
            w.tensor_f32(name, shape_of(name), std::move(data));
        }
        const std::string path = dir.path(name);
        if (!w.write(path)) throw std::runtime_error("cannot write GGUF " + path);
        return path;
    }

    const SmallLmConfig& config() const {
        return cfg_;
    }

   private:
    // LCG 随机填充：权重 ~ U(−1, 1)/√fan_in，norm 权重 ~ 1 + U(−0.1, 0.1)，bias = 0
    std::vector<float> random_fill(const std::string& name) const {
        const std::vector<int64_t> ne = shape_of(name);
        size_t n = 1;
        for (int64_t d : ne) n *= static_cast<size_t>(d);
        std::vector<float> out(n);
        uint32_t state = cfg_.seed * 2654435761u + static_cast<uint32_t>(std::hash<std::string>{}(name));
        auto next = [&]() {
            state = state * 1664525u + 1013904223u;
            return (int(state >> 8) - 8388608) / 8388608.0f;  // [−1, 1)
        };
        const bool is_norm =
            name.find("layernorm") != std::string::npos || name.find("norm.weight") != std::string::npos;
        const bool is_bias = name.find("bias") != std::string::npos;
        const float scale = 1.0f / std::sqrt(static_cast<float>(ne[0]));
        for (auto& v : out) v = is_bias ? 0.0f : is_norm ? 1.0f + 0.1f * next() : scale * next();
        return out;
    }

    SmallLmConfig cfg_;
    std::map<std::string, std::vector<float>> overrides_;
    std::set<std::string> dropped_;
    std::map<std::string, uint32_t> kv_overrides_;
    std::set<std::string> dropped_keys_;
};

// 单位矩阵（行主序，ne = [n, n]）
inline std::vector<float> identity(int n) {
    std::vector<float> w(static_cast<size_t>(n) * n, 0.0f);
    for (int i = 0; i < n; ++i) w[static_cast<size_t>(i) * n + i] = 1.0f;
    return w;
}

}  // namespace vt

#endif  // VOXCPM_TEST_LM_FIXTURE_H
