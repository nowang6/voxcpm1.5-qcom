// =============================================================================
// tensor_layout —— 张量形状/布局与张量名识别
//
// 从 quantize.cpp 抽出的内部库（quantization_core）之一：与 GGUF 读写解耦，
// 供 CLI（quantize.cpp）与 CTest 共用。只依赖 ggml 的类型与形状元信息，
// 不触碰张量数据。策略决策见 quant_policy.h，数据转换见 quant_kernel.h。
// =============================================================================

#ifndef VOXCPM_QUANT_TENSOR_LAYOUT_H
#define VOXCPM_QUANT_TENSOR_LAYOUT_H

#include <array>
#include <cstdint>
#include <string>

#include "voxcpm/common.h"

namespace voxcpm {
namespace tensor_layout {

// --keep-f16 base-N 的层号上界。
struct QuantizationPlan {
    int max_base_layer = -1;
};

// 与 ggml_tensor 解耦的张量形状描述（维度数 + 各维长度）
struct TensorLayout {
    int n_dims = 0;
    std::array<int64_t, GGML_MAX_DIMS> ne = {1, 1, 1, 1};
};

// ---- 字符串小工具 ----
bool has_prefix(const std::string& value, const std::string& prefix);
bool has_suffix(const std::string& value, const std::string& suffix);

// 是否为浮点张量类型（量化只接受浮点输入）
bool is_float_tensor_type(ggml_type type);

// 是否直接透传（既不是浮点也不是量化类型，通常是整数元数据类张量，原样拷贝）
bool should_passthrough_tensor_type(ggml_type type);

QuantizationPlan build_quantization_plan(gguf_context* gguf_ctx);

// 是否为归一化层权重
bool is_norm_tensor_name(const std::string& name);

// ---- AudioVAE 专属识别 ----
bool is_audio_vae_tensor_name(const std::string& name);
bool is_audio_vae_weight_name(const std::string& name);
// depthwise 7×1×C：折叠后行宽 7 不能整除 32，量化收益差，F16 保护
bool is_audio_vae_depthwise_weight(const ggml_tensor* tensor, const std::string& name);
// decoder 内的转置卷积核（audio_vae.decoder.model.{N}.block.1.weight）
bool is_audio_vae_transpose_conv_weight(const std::string& name);
// audio_vae 普通卷积核（不是 depthwise、不是 transpose_conv）——可量化，3D 折叠
bool is_audio_vae_regular_conv_weight(const ggml_tensor* tensor, const std::string& name);

// dit 的 SwiGLU MLP 权重（dit.decoder.layers.{N≥1}.mlp.{gate,up,down}_proj.weight）
bool is_dit_swiglu_mlp_weight(const std::string& name);

// ---- 形状与布局 ----
TensorLayout make_tensor_layout(const ggml_tensor* tensor);

// 3D 折叠：audio_vae 卷积核（regular conv 与 transpose_conv）在目标类型为量化时
// 折叠为 2D [ne0*ne1, ne2]（纯 reshape，扁平元素序不变）；其余原样返回
TensorLayout choose_output_layout(const ggml_tensor* tensor, const std::string& name, ggml_type output_type);

int64_t layout_nelements(const TensorLayout& layout);

// 按目标类型与布局生成输出张量元信息（data 置空，nb[] 按 ggml 规则重算）
ggml_tensor make_output_tensor_metadata(const ggml_tensor* tensor, ggml_type output_type, const TensorLayout& layout);

// 形状不兼容目标类型时的兜底判定（行宽须整除目标块大小）
bool tensor_can_change_type(const ggml_tensor* tensor, const std::string& name, ggml_type dst_type,
                            const TensorLayout& layout);

}  // namespace tensor_layout
}  // namespace voxcpm

#endif  // VOXCPM_QUANT_TENSOR_LAYOUT_H
