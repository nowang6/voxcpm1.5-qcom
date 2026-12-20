#pragma once

#include "voxcpm/seq-qc.h"
#include "voxcpm/unified-cfm.h"

namespace voxcpm {

// 蒸馏 DiT 的 Q4 请求兼容旧部署。保持文件精度，仅重排第 1～n_layer−1 层已有的 Q8 SwiGLU
// （VoxCPM-0.5B 第 1～3 层 9 个，VoxCPM1.5 第 1～7 层 21 个；DiT 全 F16 的候选为 0 个）。
// 显式 cpu_q8 + all/attn 仍可做对照，off 在调用方跳过。
inline bool dit_preserve_precision(bool distill, bool q4, const std::string& scope) {
    return distill && (q4 || scope == "mlp");
}

inline std::vector<SeqQCSlot> dit_q8_mlp_slots(LocDiTWeights& weights, const std::string& scope) {
    std::vector<SeqQCSlot> slots;
    if (scope != "mlp" && scope != "all") return slots;
    for (size_t i = 1; i < weights.layers.size(); ++i) {
        auto& layer = weights.layers[i];
        auto add = [&](const char* name, ggml_tensor*& weight) {
            if (weight && weight->type == GGML_TYPE_Q8_0) slots.push_back({name, static_cast<int>(i), weight, &weight});
        };
        add("gate_proj", layer.gate_proj);
        add("up_proj", layer.up_proj);
        add("down_proj", layer.down_proj);
    }
    return slots;
}

}  // namespace voxcpm
