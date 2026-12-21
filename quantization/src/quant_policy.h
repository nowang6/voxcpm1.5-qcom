// =============================================================================
// quant_policy —— 量化策略：选项、目标类型选择、F16 分组与单张量最终决策
//
// 从 quantize.cpp 抽出的内部库（quantization_core）之一，供 CLI 与 CTest 共用。
// choose_target_type 只给初选类型；整数透传、F16 分组、布局折叠与形状回退的
// 交互在 decide_tensor 里收口，测试应以 decide_tensor 的最终决策为准。
// =============================================================================

#ifndef VOXCPM_QUANT_POLICY_H
#define VOXCPM_QUANT_POLICY_H

#include <cstdint>
#include <string>
#include <vector>

#include "tensor_layout.h"
#include "voxcpm/common.h"

namespace voxcpm {
namespace quant_policy {

using tensor_layout::QuantizationPlan;
using tensor_layout::TensorLayout;

// 量化参数（CLI 解析结果 + 内部运行参数）
struct QuantizeOptions {
    std::string input_path;
    std::string output_path;
    ggml_ftype file_type = GGML_FTYPE_MOSTLY_Q4_0;
    std::string keep_f16;  // 独立精度实验，默认不改变任何权重
    int n_threads = 4;
    bool dry_run = false;
};

// 参数/分组校验失败：抛 std::runtime_error（与 CLI 其余 fail() 同口径）
[[noreturn]] void fail(const std::string& message);

// ggml_ftype 是否是当前工具支持的输出类型
bool is_supported_output_type(ggml_ftype type);

// 把 ggml_ftype 翻成"基础类型"（audio_vae regular conv 与未命中任何规则的兜底）
ggml_type quantize_base_type(ggml_ftype file_type);

// 通用保留组：stop* / 1D / .bias / .alpha / *_norm.weight / special_token
bool should_preserve_tensor(const ggml_tensor* tensor, const std::string& name);

// AudioVAE 子树的输出类型选择（非 audio_vae 返回 GGML_TYPE_COUNT）
ggml_type choose_audio_vae_target_type(const ggml_tensor* tensor, const std::string& name, ggml_ftype file_type);

// --keep-f16 分组 → 受保护前缀。实验只允许将原本 Q8_0 的矩阵改为 F16。
// 用完整层前缀，避免第 2 层匹配第 20 层。每个文件只解析一次。
std::vector<std::string> f16_prefixes(const std::string& groups, const QuantizationPlan& plan);

// 初选目标类型（未含 F16 分组覆盖、布局折叠与形状回退）
ggml_type choose_target_type(const ggml_tensor* tensor, const std::string& name, ggml_ftype file_type);

// 单张量最终决策
struct TensorDecision {
    ggml_type output_type = GGML_TYPE_COUNT;
    TensorLayout output_layout;
    bool policy_preserved = false;  // 透传或类型未变（非形状回退）
    bool shape_preserved = false;   // 因行宽不整除目标块大小而原样保留
    bool quantized = false;         // 输出类型与输入类型不同（当前统计语义）
};

// 单张量的完整决策：整数透传 → 初选 → F16 分组（仅 Q8_0 → F16）→ 布局折叠 →
// 形状回退（regular conv 降 F16，其余原样保留）。输入须为浮点或可透传类型，
// 其他类型由调用方先行拒绝。
TensorDecision decide_tensor(const ggml_tensor* tensor, const std::string& name, const QuantizeOptions& options,
                             const std::vector<std::string>& f16_prefixes);

}  // namespace quant_policy
}  // namespace voxcpm

#endif  // VOXCPM_QUANT_POLICY_H
