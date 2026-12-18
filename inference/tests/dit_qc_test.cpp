// 无需 I8MM，直接检查蒸馏 DiT 在分配 REPACK 缓冲区之前选中的权重。
#include <set>

#include "../src/dit-qc.h"

int main() {
    using namespace voxcpm;
    if (!dit_preserve_precision(true, true, "mlp") || !dit_preserve_precision(true, true, "all") ||
        !dit_preserve_precision(true, false, "mlp") || dit_preserve_precision(true, false, "all") ||
        dit_preserve_precision(false, true, "mlp"))
        return 1;

    ggml_tensor f16{}, q8{};
    f16.type = GGML_TYPE_F16;
    q8.type = GGML_TYPE_Q8_0;
    LocDiTWeights weights;
    weights.layers.resize(4);
    std::set<ggml_tensor**> expected;
    for (size_t i = 0; i < weights.layers.size(); ++i) {
        auto& layer = weights.layers[i];
        layer.q_proj = layer.k_proj = layer.v_proj = layer.o_proj = &q8;
        layer.gate_proj = layer.up_proj = layer.down_proj = i == 0 ? &f16 : &q8;
        if (i != 0) expected.insert({&layer.gate_proj, &layer.up_proj, &layer.down_proj});
    }
    auto slots = dit_q8_mlp_slots(weights, "mlp");
    if (slots.size() != 9 || !dit_q8_mlp_slots(weights, "attn").empty()) return 2;
    for (auto& s : slots) {
        if (s.layer < 1 || s.layer > 3 || s.src != &q8 || expected.erase(s.shadow) != 1) return 3;
    }

    // 更换 GGUF 后，仍须跳过第 0 层和所有 F16 源。
    weights.layers[0].down_proj = &q8;
    weights.layers[1].up_proj = &f16;
    slots = dit_q8_mlp_slots(weights, "all");
    if (slots.size() != 8) return 4;
    for (const auto& s : slots)
        if (s.layer == 0 || s.src != &q8) return 5;
    return 0;
}
