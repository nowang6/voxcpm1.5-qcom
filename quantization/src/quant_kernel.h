// =============================================================================
// quant_kernel —— 浮点转换与按行并行量化
//
// 从 quantize.cpp 抽出的内部库（quantization_core）之一，供 CLI 与 CTest 共用。
// 不依赖 GGUF，只处理内存中的张量数据与行缓冲。
// =============================================================================

#ifndef VOXCPM_QUANT_KERNEL_H
#define VOXCPM_QUANT_KERNEL_H

#include <cstdint>
#include <vector>

#include "voxcpm/common.h"

namespace voxcpm {
namespace quant_kernel {

// F32/F16/BF16 张量数据 → f32 行缓冲（元素序即张量扁平序）。不支持的类型返回 false
bool convert_tensor_to_f32(const ggml_tensor* tensor, std::vector<float>* dst);

// f32 行缓冲 → F32/F16 字节缓冲。其余类型（含量化类型）返回 false
bool convert_f32_to_type(const std::vector<float>& src, ggml_type dst_type, std::vector<uint8_t>* dst);

// 按行并行量化：每块行数 max(1, 65536 / 行宽)，各线程从共享游标自取块并以
// ggml_quantize_chunk 写入 dst 对应行偏移；每次写入后用 ggml_validate_row_data
// 校验。dst 尺寸恒为 ggml_row_size × n_rows；返回 false 表示字节数或校验失败。
// 输出与线程数无关（无归约），可与单次 ggml_quantize_chunk 逐字节比较。
bool quantize_rows_parallel(ggml_type dst_type, const std::vector<float>& src, int64_t n_rows, int64_t n_per_row,
                            int n_threads, std::vector<uint8_t>* dst);

}  // namespace quant_kernel
}  // namespace voxcpm

#endif  // VOXCPM_QUANT_KERNEL_H
