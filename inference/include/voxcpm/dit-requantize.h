/**
 * @file dit-requantize.h
 * @brief 2D 权重运行时重量化（F16/Q8_0 → 行级 Q8_0/Q4_0）
 *
 * seq-qc 三步法派生 CPU REPACK 影子权重时，F16 / Q8_0 源按 pass 的目标类型
 * 重量化为 ggml 规范布局字节流（见 seq-qc.h）。
 */

#ifndef VOXCPM_DIT_REQUANTIZE_H
#define VOXCPM_DIT_REQUANTIZE_H

#include <cstdint>
#include <vector>

struct ggml_tensor;  // 前向声明，避免依赖 ggml 完整头

namespace voxcpm {

/**
 * @brief F16 2D 权重 → 行级 Q8_0 字节流
 *
 * 输入：src 必须是 GGML_TYPE_F16、2D；ne[0]=N（行宽）、ne[1]=K（行数）。
 *   ggml 列主序：元素 (n, k) 位于 src->data[k*N + n]。
 *   N 必须 32 的倍数（Q8_0 块大小约束）。
 *
 * 输出：out 写入 K * (N/32) 个 34 字节块；每块 = F16 scale (2B) + 32 int8 q 值。
 *   scale = amax / 127（F16 存储）；q[i] = round(w[i] / scale) clamp int8。
 *
 * 行内 32 元素共享 scale——与 ggml 内置 Q8_0 布局一致，可直接 memcpy 到
 * `ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, N, K)` 的 data 区。
 *
 * @return true 成功；false 输入类型/维度不匹配。
 */
bool requantize_f16_to_q8_0(const ggml_tensor* src, std::vector<uint8_t>& out);

/**
 * @brief F16 2D 权重 → 行级 Q4_0 字节流（CPU REPACK I8MM 路径用）
 *
 * 与 requantize_f16_to_q8_0 同形；输出 ggml Q4_0 规范布局：K * (N/32) 个
 * 18 字节块（F16 scale d + 16B 半字节包）。量化语义与 quantize_row_q4_0_ref
 * 一致（ggml-quants.c:113-146）：max 取绝对值最大元素的带符号值，d = max / -8，
 * q = clamp((x/d) + 8.5) ∈ [0,15]；块内元素 j → 字节 j 低半字节，元素 j+16 →
 * 字节 j 高半字节。可直接 memcpy 到 GGML_TYPE_Q4_0 的 [N, K] 张量 data 区。
 *
 * @return true 成功；false 输入类型/维度不匹配。
 */
bool requantize_f16_to_q4_0(const ggml_tensor* src, std::vector<uint8_t>& out);

/**
 * @brief Q8_0 2D 权重 → 行级 Q4_0 字节流（LM decode q4_0_repk 影子集用，
 *        见 seq-qc.h 的 LMQCSpec）
 *
 * 源块先按 ggml Q8_0 语义反量化（F16 d × int8），块内再按 requantize_f16_to_q4_0
 * 同款算法（quantize_row_q4_0_ref 同构）出 Q4_0。Q8_0 反量化即原始权重的低噪声
 * 还原，二次定点化引入 Q4_0 量级的额外噪声（块 32 共享 scale）。
 *
 * 输入约束同 requantize_f16_to_q8_0（GGML_TYPE_Q8_0、2D、ne[0]%32==0）。
 *
 * @return true 成功；false 输入类型/维度不匹配。
 */
bool requantize_q8_0_to_q4_0(const ggml_tensor* src, std::vector<uint8_t>& out);

}  // namespace voxcpm

#endif  // VOXCPM_DIT_REQUANTIZE_H
