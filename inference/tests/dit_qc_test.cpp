// 无需 I8MM，直接检查蒸馏 DiT 在分配 REPACK 缓冲区之前选中的权重。
// 层数按 VoxCPM1.5 蒸馏 DiT（8 层）：第 1～7 层 SwiGLU 共 21 个 Q8_0；
// VoxCPM-0.5B 为 4 层 9 个，遍历逻辑相同，仅层数不同。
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
    weights.layers.resize(8);
    std::set<ggml_tensor**> expected;
    for (size_t i = 0; i < weights.layers.size(); ++i) {
        auto& layer = weights.layers[i];
        layer.q_proj = layer.k_proj = layer.v_proj = layer.o_proj = &q8;
        layer.gate_proj = layer.up_proj = layer.down_proj = i == 0 ? &f16 : &q8;
        if (i != 0) expected.insert({&layer.gate_proj, &layer.up_proj, &layer.down_proj});
    }
    auto slots = dit_q8_mlp_slots(weights, "mlp");
    if (slots.size() != 21 || !dit_q8_mlp_slots(weights, "attn").empty()) return 2;
    for (auto& s : slots) {
        if (s.layer < 1 || s.layer > 7 || s.src != &q8 || expected.erase(s.shadow) != 1) return 3;
    }

    // 更换 GGUF 后，仍须跳过第 0 层和所有 F16 源：
    // 第 0 层 down_proj 改 Q8 不入选；第 1 层 up_proj 改 F16 后该层只剩 2 个。
    weights.layers[0].down_proj = &q8;
    weights.layers[1].up_proj = &f16;
    slots = dit_q8_mlp_slots(weights, "all");
    if (slots.size() != 20) return 4;
    for (const auto& s : slots)
        if (s.layer == 0 || s.src != &q8) return 5;

    // 保留 DiT 全 F16 的候选（如 --keep-f16 dit 导出的 GGUF）：无 Q8_0 可重排，
    // 影子请求为空操作，派生日志应显示候选=0 而非任何转精度计数。
    for (auto& layer : weights.layers) layer.gate_proj = layer.up_proj = layer.down_proj = &f16;
    if (!dit_q8_mlp_slots(weights, "mlp").empty() || !dit_q8_mlp_slots(weights, "all").empty()) return 6;
    return 0;
}
