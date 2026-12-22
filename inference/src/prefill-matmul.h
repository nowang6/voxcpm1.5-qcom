#pragma once
#include "ggml.h"
namespace voxcpm {
struct PrefillMatmul {
    bool enabled = false;
    ggml_tensor *last = nullptr, *half = nullptr;
    int hits[4] = {}, casts = 0;
    ggml_tensor* project(ggml_context*, ggml_tensor*, ggml_tensor*);
};
}  // namespace voxcpm
