#pragma once
#include "ggml.h"
namespace voxcpm {
bool p0_i8mm();
inline bool vae_q8_valid_width(int64_t k) {
    return k > 0 && k % 64 == 0;
}
ggml_tensor* vae_q8_matmul(ggml_context*, ggml_tensor*, ggml_tensor*, int threads);
}  // namespace voxcpm
