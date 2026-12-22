#pragma once
#include "ggml.h"
namespace voxcpm {
// 生命周期限于一次静态图构建，共享相邻投影的激活量化节点。
// 输入是否变化由 packed->src[0] 判断，与 dit-matmul.cpp 的 DitF16Input 同一写法。
struct FeatMatmul {
    bool enabled;
    ggml_tensor* packed = nullptr;
    int hits = 0, packs = 0;
    ggml_tensor* project(ggml_context*, ggml_tensor* w, ggml_tensor* x);
};
}  // namespace voxcpm
