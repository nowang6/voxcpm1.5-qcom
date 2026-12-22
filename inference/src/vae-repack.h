#pragma once
#include <cstring>

#include "ggml.h"
namespace voxcpm {
inline void vae_store_lane_block(uint8_t* group, int row, const uint8_t* block) {
    std::memcpy(group + 2 * row, block, 2);
    for (int t = 0; t < 8; ++t) std::memcpy(group + 8 + 16 * t + 4 * row, block + 2 + 4 * t, 4);
}
void vae_pack_lane(void* out, const void* src, int k, int m);
bool p0_i8mm();
inline bool vae_q8_valid_width(int64_t k) {
    return k > 0 && k % 64 == 0;
}
ggml_tensor* vae_q8_matmul(ggml_context*, ggml_tensor*, ggml_tensor*, int threads);
}  // namespace voxcpm
