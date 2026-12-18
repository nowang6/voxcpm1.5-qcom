#pragma once

#include "ggml.h"

namespace voxcpm {
// 五列内核在本进程是否启用：已编译、CPU 支持 FP16FML 且未被 VOXCPM_DIT_FMLAL=off 关闭。
// 只说明建图会选用 custom op，不保证具体形状命中。未启用时行分配不会生效，
// tts.cpp 也不为它改变线程池。
bool dit_fmlal_enabled();
// 非连续布局、其他形状或不支持 FP16FML 的 CPU 使用 ggml_mul_mat。
ggml_tensor* dit_mul_mat(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x);
}  // namespace voxcpm
