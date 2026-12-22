#pragma once
#include "voxcpm/audio-vae.h"
namespace voxcpm {
struct AudioVAEDepthwiseConvOpData {
    int stride = 1;
    int dilation = 1;
    int padding = 0;
};
ggml_tensor* stream_dw(ggml_context*, ggml_tensor*, ggml_tensor*, ggml_tensor*, AudioVAEDepthwiseConvOpData*,
                       AudioVAEStreamWiring*, int, bool);
}  // namespace voxcpm
