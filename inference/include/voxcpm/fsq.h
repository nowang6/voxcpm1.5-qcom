/**
 * @file fsq.h
 * @brief FSQ 标量量化：round(tanh(x)·scale)/scale（BaseLM fsq_layer 的自定义算子内核）
 *
 * 供 base-lm.cpp 的 ggml_map_custom1 回调与 tests/fsq_test.cpp 共用，保证测试覆盖的
 * 是生产使用的同一舍入实现。header-only，不依赖 ggml。
 */

#ifndef VOXCPM_FSQ_H
#define VOXCPM_FSQ_H

#include <cmath>

namespace voxcpm {

// 舍入规则：torch.round 为 round-half-to-even，默认舍入模式下的 rintf 精确匹配；
// 不能用 std::round（半整数远离零）或 floorf(x+0.5)（±0.5 格点差一个网格）。
// scaled 已是 tanh(x)·scale；单独暴露以便在舍入输入上验证半整数规则。
inline float fsq_round_scaled(float scaled, float scale) {
    return rintf(scaled) / scale;
}

inline float fsq_quantize(float x, float scale) {
    return fsq_round_scaled(tanhf(x) * scale, scale);
}

}  // namespace voxcpm

#endif  // VOXCPM_FSQ_H
