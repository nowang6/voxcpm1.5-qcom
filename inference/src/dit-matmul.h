#pragma once

#include "ggml.h"

namespace voxcpm {
// 九列仅用于单分支学生。Q8 还要求模型已经派生了 CPU_REPACK 权重。
const char* dit9_mode();
bool dit9_f16_enabled();
bool dit9_q8_enabled();
enum class Dit9Kernel { kGgml, kF16, kQ8 };
// protected_q8 仅由蒸馏精度保护下的同精度重排路径设置。
Dit9Kernel dit9_kernel(const ggml_tensor* w, bool protected_q8);
// 仅在同一组 QKV 或 Gate/Up 建图时使用，激活归图 arena 管理。
struct DitF16Input {
    ggml_tensor* half = nullptr;
};
// 仅为九列蒸馏图尝试专用内核。非连续布局、其他形状与不支持的 CPU 回退 ggml。
ggml_tensor* dit_mul_mat(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, bool student9, bool protected_q8 = false,
                         DitF16Input* shared = nullptr);
// 仅在三个投影全部符合受保护 Q8 九列布局时建图，否则返回 nullptr。
ggml_tensor* dit9_q8_mlp(ggml_context* ctx, ggml_tensor* gate, ggml_tensor* up, ggml_tensor* down, ggml_tensor* x,
                         bool student9, bool protected_q8);
}  // namespace voxcpm
