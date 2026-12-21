// tensor_layout —— 张量形状/布局与张量名识别（实现自 quantize.cpp 原样抽出）

#include "tensor_layout.h"

#include <algorithm>
#include <array>
#include <cctype>

namespace voxcpm {
namespace tensor_layout {

bool has_prefix(const std::string& value, const std::string& prefix) {
    return value.size() >= prefix.size() && value.compare(0, prefix.size(), prefix) == 0;
}

bool has_suffix(const std::string& value, const std::string& suffix) {
    return value.size() >= suffix.size() && value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// 是否为浮点张量类型（量化只接受浮点输入）
bool is_float_tensor_type(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

// 是否直接透传（既不是浮点也不是量化类型，通常是整数元数据类张量，原样拷贝）
bool should_passthrough_tensor_type(ggml_type type) {
    return !is_float_tensor_type(type) && !ggml_is_quantized(type);
}

static bool parse_block_index(const std::string& name, const std::string& prefix, int* block_index) {
    if (!has_prefix(name, prefix)) {
        return false;
    }

    size_t offset = prefix.size();
    size_t end = offset;
    while (end < name.size() && std::isdigit(static_cast<unsigned char>(name[end]))) {
        ++end;
    }
    if (end == offset || end >= name.size() || name[end] != '.') {
        return false;
    }

    *block_index = std::stoi(name.substr(offset, end - offset));
    return true;
}

QuantizationPlan build_quantization_plan(gguf_context* gguf_ctx) {
    QuantizationPlan plan;
    const int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const std::string name = gguf_get_tensor_name(gguf_ctx, i);
        int layer = -1;
        if (parse_block_index(name, "base_lm.layers.", &layer)) {
            plan.max_base_layer = std::max(plan.max_base_layer, layer);
        }
    }

    return plan;
}

// 是否为归一化层权重
bool is_norm_tensor_name(const std::string& name) {
    return has_suffix(name, "_norm.weight") || has_suffix(name, ".output_norm.weight") || name == "output_norm.weight";
}

// ---- AudioVAE 专属识别 ----
bool is_audio_vae_tensor_name(const std::string& name) {
    return has_prefix(name, "audio_vae.");
}

bool is_audio_vae_weight_name(const std::string& name) {
    return is_audio_vae_tensor_name(name) && has_suffix(name, ".weight");
}

// depthwise 7×1×C：折叠后行宽 7 不能整除 32，量化收益差，F16 保护
bool is_audio_vae_depthwise_weight(const ggml_tensor* tensor, const std::string& name) {
    return is_audio_vae_weight_name(name) && ggml_n_dims(tensor) == 3 && tensor->ne[0] == 7 && tensor->ne[1] == 1;
}

// decoder 内的转置卷积核（audio_vae.decoder.model.{N}.block.1.weight）。
bool is_audio_vae_transpose_conv_weight(const std::string& name) {
    static const std::string prefix = "audio_vae.decoder.model.";
    if (!has_prefix(name, prefix)) {
        return false;
    }

    size_t pos = prefix.size();
    size_t end = pos;
    while (end < name.size() && std::isdigit(static_cast<unsigned char>(name[end]))) {
        ++end;
    }
    if (end == pos || end >= name.size() || name[end] != '.') {
        return false;
    }

    return name.compare(end + 1, std::string::npos, "block.1.weight") == 0;
}

// audio_vae 普通卷积核（不是 depthwise、不是 transpose_conv）——可量化，3D 折叠
bool is_audio_vae_regular_conv_weight(const ggml_tensor* tensor, const std::string& name) {
    return is_audio_vae_weight_name(name) && !is_audio_vae_depthwise_weight(tensor, name) &&
           !is_audio_vae_transpose_conv_weight(name);
}

// dit 的 SwiGLU MLP 权重（dit.decoder.layers.{N≥1}.mlp.{gate,up,down}_proj.weight）。
// 与端侧运行时 Q8_0 派生（inference 的 requantize_f16_to_q8_0）同算法；layer0
// 排除——cond token 激活离群值 max≈200，全 Q8 数值失败（实测否决）。
bool is_dit_swiglu_mlp_weight(const std::string& name) {
    static const std::string prefix = "dit.decoder.layers.";
    if (!has_prefix(name, prefix)) {
        return false;
    }

    size_t pos = prefix.size();
    size_t end = pos;
    while (end < name.size() && std::isdigit(static_cast<unsigned char>(name[end]))) {
        ++end;
    }
    if (end == pos || end >= name.size() || name[end] != '.') {
        return false;
    }
    if (name[pos] == '0') {
        return false;  // layer0：激活离群值，保持 F16
    }

    // 比较起点为 end+1（层号后的 '.' 之后），suffix 不带前导点
    static const std::array<std::string, 3> suffixes = {
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    };
    for (const auto& suffix : suffixes) {
        if (name.compare(end + 1, std::string::npos, suffix) == 0) {
            return true;
        }
    }
    return false;
}

// ---- 形状与布局 ----
TensorLayout make_tensor_layout(const ggml_tensor* tensor) {
    VOXCPM_ASSERT(tensor != nullptr);

    TensorLayout layout;
    layout.n_dims = ggml_n_dims(tensor);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        layout.ne[static_cast<size_t>(i)] = tensor->ne[i];
    }
    return layout;
}

// 3D 折叠适用于 audio_vae 卷积核（regular conv 与 transpose_conv，避开
// depthwise）。两者折叠均为纯 reshape [ne0*ne1, ne2]，保持反量化后扁平元素
// 序与原 F16 完全一致：
//   - regular conv（ggml ne=[K, Cin, Cout]）→ [K*Cin, Cout]，行内 j = cin*K + k
//   - transpose_conv（ggml ne=[K, Cout, Cin]）→ [K*Cout, Cin]，行内 j = cout*K + k
//     （inference/audio-vae.cpp unfold_transpose_conv1d_weight /
//     reorder_convt_weight_q8_0 的契约布局）
// 折叠后行宽能整除 32 时才允许走量化；折叠失败经 tensor_can_change_type 兜底
// 原样保留（skipped_for_shape）。
TensorLayout choose_output_layout(const ggml_tensor* tensor, const std::string& name, ggml_type output_type) {
    TensorLayout layout = make_tensor_layout(tensor);
    const bool is_foldable_conv =
        is_audio_vae_regular_conv_weight(tensor, name) || is_audio_vae_transpose_conv_weight(name);
    if (!is_foldable_conv || !ggml_is_quantized(output_type) || ggml_n_dims(tensor) != 3) {
        return layout;
    }

    layout.n_dims = 2;
    layout.ne[0] = tensor->ne[0] * tensor->ne[1];
    layout.ne[1] = tensor->ne[2];
    layout.ne[2] = 1;
    layout.ne[3] = 1;
    return layout;
}

int64_t layout_nelements(const TensorLayout& layout) {
    int64_t total = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        total *= layout.ne[static_cast<size_t>(i)];
    }
    return total;
}

ggml_tensor make_output_tensor_metadata(const ggml_tensor* tensor, ggml_type output_type, const TensorLayout& layout) {
    VOXCPM_ASSERT(tensor != nullptr);

    ggml_tensor out = *tensor;
    out.type = output_type;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        out.ne[i] = layout.ne[static_cast<size_t>(i)];
    }

    const int64_t blck_size = ggml_blck_size(output_type);
    VOXCPM_ASSERT(blck_size > 0);
    VOXCPM_ASSERT(out.ne[0] % blck_size == 0);

    out.nb[0] = ggml_type_size(output_type);
    out.nb[1] = out.nb[0] * (out.ne[0] / blck_size);
    for (int i = 2; i < GGML_MAX_DIMS; ++i) {
        out.nb[i] = out.nb[i - 1] * out.ne[i - 1];
    }
    out.data = nullptr;
    return out;
}

// 形状不兼容目标类型时的兜底：
//   - audio_vae regular conv weight 折叠失败 → 降级 F16
//   - audio_vae transpose_conv weight 折叠失败 → 原样保留（未折叠 3D 行宽
//     K∈{16,10,4} 不整除 32，走 skipped_for_shape；已在役 4 个核折叠后行宽
//     均整除，不触发）
//   - 其余 → 原样保留，计入 skipped_for_shape
bool tensor_can_change_type(const ggml_tensor* tensor, const std::string&, ggml_type dst_type,
                            const TensorLayout& layout) {
    if (tensor->type == dst_type) {
        return true;
    }
    if (dst_type == GGML_TYPE_F32) {
        return true;
    }
    return layout.ne[0] % ggml_blck_size(dst_type) == 0;
}

}  // namespace tensor_layout
}  // namespace voxcpm
