#include "quant_policy.h"

#include <algorithm>
#include <charconv>
#include <sstream>
#include <stdexcept>

namespace voxcpm {
namespace quant_policy {

using tensor_layout::QuantizationPlan;
using tensor_layout::TensorLayout;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

// ggml_ftype 是否是当前工具支持的输出类型
bool is_supported_output_type(ggml_ftype type) {
    return quantize_base_type(type) != GGML_TYPE_COUNT;
}

ggml_type quantize_base_type(ggml_ftype file_type) {
    switch (file_type) {
        case GGML_FTYPE_MOSTLY_Q4_0:
            return GGML_TYPE_Q4_0;
        case GGML_FTYPE_MOSTLY_Q8_0:
            return GGML_TYPE_Q8_0;
        default:
            return GGML_TYPE_COUNT;
    }
}

// 通用保留组
bool should_preserve_tensor(const ggml_tensor* tensor, const std::string& name) {
    using tensor_layout::has_prefix;
    using tensor_layout::has_suffix;
    using tensor_layout::is_norm_tensor_name;

    if (has_prefix(name, "stop_proj.") || has_prefix(name, "stop_head.")) {
        return true;
    }
    if (ggml_n_dims(tensor) < 2) {
        return true;
    }
    if (has_suffix(name, ".bias") || has_suffix(name, ".alpha")) {
        return true;
    }
    if (is_norm_tensor_name(name)) {
        return true;
    }
    if (name == "feat_encoder.special_token") {
        return true;
    }
    return false;
}

// AudioVAE 子树的输出类型选择
ggml_type choose_audio_vae_target_type(const ggml_tensor* tensor, const std::string& name, ggml_ftype file_type) {
    using tensor_layout::has_suffix;
    using tensor_layout::is_audio_vae_depthwise_weight;
    using tensor_layout::is_audio_vae_tensor_name;
    using tensor_layout::is_audio_vae_transpose_conv_weight;

    VOXCPM_ASSERT(tensor != nullptr);

    if (!is_audio_vae_tensor_name(name)) {
        return GGML_TYPE_COUNT;
    }
    if (has_suffix(name, ".bias") || has_suffix(name, ".alpha")) {
        return tensor->type;
    }
    if (is_audio_vae_depthwise_weight(tensor, name)) {
        return GGML_TYPE_F16;
    }
    // 转置卷积折叠成 [K*Cout, Cin] 后使用 Q8_0。
    if (is_audio_vae_transpose_conv_weight(name)) {
        return GGML_TYPE_Q8_0;
    }

    const ggml_type base_type = quantize_base_type(file_type);
    VOXCPM_ASSERT(base_type != GGML_TYPE_COUNT);
    return base_type;
}

// 实验只允许将原本 Q8_0 的矩阵改为 F16。用完整层前缀，避免第 2 层匹配第 20 层。
std::vector<std::string> f16_prefixes(const std::string& groups, const QuantizationPlan& plan) {
    using tensor_layout::has_prefix;

    std::vector<std::string> prefixes;
    std::istringstream input(groups);
    std::string group;
    while (std::getline(input, group, ',')) {
        std::string prefix;
        if (group == "dit")
            prefix = "dit.";
        else if (group == "fsq")
            prefix = "fsq_layer.";
        else if (group == "enc-proj")
            prefix = "enc_to_lm_proj.";
        else if (has_prefix(group, "base-")) {
            int layer = 0;
            const auto end = group.data() + group.size();
            const auto parsed = std::from_chars(group.data() + 5, end, layer);
            if (parsed.ec != std::errc{} || layer < 0 || layer > plan.max_base_layer ||
                group.substr(0, parsed.ptr - group.data()) != "base-" + std::to_string(layer)) {
                fail("invalid --keep-f16 group: " + group);
            }
            prefix = "base_lm.layers." + std::to_string(layer) + ".";
            if (parsed.ptr != end) {
                const std::string suffix(parsed.ptr, end - parsed.ptr);
                if (suffix == "-q" || suffix == "-k" || suffix == "-v" || suffix == "-o")
                    prefix += "self_attn.";
                else if (suffix == "-gate" || suffix == "-up" || suffix == "-down")
                    prefix += "mlp.";
                else
                    fail("invalid --keep-f16 group: " + group);
                prefix += suffix.substr(1) + "_proj.weight";
            }
        } else {
            fail("unknown --keep-f16 group: " + group);
        }
        if (std::find(prefixes.begin(), prefixes.end(), prefix) != prefixes.end()) {
            fail("duplicate --keep-f16 group: " + group);
        }
        for (const auto& previous : prefixes) {
            if (has_prefix(prefix, previous) || has_prefix(previous, prefix))
                fail("overlapping --keep-f16 group: " + group);
        }
        prefixes.push_back(prefix);
    }
    return prefixes;
}

ggml_type choose_target_type(const ggml_tensor* tensor, const std::string& name, ggml_ftype file_type) {
    using tensor_layout::has_prefix;
    using tensor_layout::is_dit_swiglu_mlp_weight;

    const ggml_type audio_vae_type = choose_audio_vae_target_type(tensor, name, file_type);
    if (audio_vae_type != GGML_TYPE_COUNT) {
        return audio_vae_type;
    }
    if (should_preserve_tensor(tensor, name)) {
        return tensor->type;
    }

    const ggml_type base_type = quantize_base_type(file_type);
    VOXCPM_ASSERT(base_type != GGML_TYPE_COUNT);

    // DiT 规则优先于 Q8_0 基础类型。第 1～7 层的 21 个 SwiGLU 矩阵用 Q8_0，
    // 第 0 层和其余二维权重保留 F16。层保护依据与复验要求见架构文档 D4。
    if (has_prefix(name, "dit.") && ggml_is_matrix(tensor)) {
        if (is_dit_swiglu_mlp_weight(name)) {
            return GGML_TYPE_Q8_0;
        }
        return GGML_TYPE_F16;
    }

    if (has_prefix(name, "base_lm.") || has_prefix(name, "residual_lm.") || has_prefix(name, "feat_encoder.") ||
        has_prefix(name, "fsq_layer.") || name == "lm_to_dit_proj.weight" || name == "res_to_dit_proj.weight" ||
        name == "enc_to_lm_proj.weight") {
        return GGML_TYPE_Q8_0;
    }
    return base_type;
}

TensorDecision decide_tensor(const ggml_tensor* tensor, const std::string& name, const QuantizeOptions& options,
                             const std::vector<std::string>& f16_prefixes) {
    using tensor_layout::choose_output_layout;
    using tensor_layout::has_prefix;
    using tensor_layout::is_audio_vae_regular_conv_weight;
    using tensor_layout::make_tensor_layout;
    using tensor_layout::should_passthrough_tensor_type;
    using tensor_layout::tensor_can_change_type;

    TensorDecision decision;
    const bool passthrough_type = should_passthrough_tensor_type(tensor->type);
    const ggml_type desired_type =
        passthrough_type ? tensor->type : choose_target_type(tensor, name, options.file_type);
    decision.output_type = desired_type;
    // F16 分组：只把原本 Q8_0 的矩阵改为 F16
    if (desired_type == GGML_TYPE_Q8_0 &&
        std::any_of(f16_prefixes.begin(), f16_prefixes.end(), [&](const auto& p) { return has_prefix(name, p); })) {
        decision.output_type = GGML_TYPE_F16;
    }
    decision.output_layout =
        passthrough_type ? make_tensor_layout(tensor) : choose_output_layout(tensor, name, decision.output_type);
    // 形状回退：行宽不整除目标块大小时，audio_vae 普通卷积降 F16（不记形状跳过），
    // 其余原样保留并记 skipped_for_shape
    if (!passthrough_type && decision.output_type != tensor->type &&
        !tensor_can_change_type(tensor, name, decision.output_type, decision.output_layout)) {
        if (is_audio_vae_regular_conv_weight(tensor, name) && ggml_is_quantized(decision.output_type)) {
            decision.output_type = GGML_TYPE_F16;
            decision.output_layout = choose_output_layout(tensor, name, decision.output_type);
        } else {
            decision.shape_preserved = true;
            decision.output_type = tensor->type;
            decision.output_layout = make_tensor_layout(tensor);
        }
    }
    decision.policy_preserved = passthrough_type || (decision.output_type == tensor->type && !decision.shape_preserved);
    decision.quantized = decision.output_type != tensor->type;
    return decision;
}

}  // namespace quant_policy
}  // namespace voxcpm
