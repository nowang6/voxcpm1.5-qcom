/**
 * @file common.h
 * @brief VoxCPM Common Definitions
 *
 * Common macros, types, and utilities for VoxCPM GGML implementation.
 */

#ifndef VOXCPM_COMMON_H
#define VOXCPM_COMMON_H

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// GGML headers
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

namespace voxcpm {

// =============================================================================
// Version
// =============================================================================

constexpr int VOXCPM_VERSION_MAJOR = 0;
constexpr int VOXCPM_VERSION_MINOR = 1;
constexpr int VOXCPM_VERSION_PATCH = 0;

// =============================================================================
// Macros
// =============================================================================

#define VOXCPM_UNUSED(x) (void)(x)

#define VOXCPM_ASSERT(x)                                                           \
    do {                                                                           \
        if (!(x)) {                                                                \
            fprintf(stderr, "VOXCPM_ASSERT: %s:%d: %s\n", __FILE__, __LINE__, #x); \
            abort();                                                               \
        }                                                                          \
    } while (0)

// =============================================================================
// fp16 权重组图辅助
// =============================================================================

// 权重按 GGUF 中的原生类型常驻(F16/Q8_0/F32,见 weight-store)。ggml 的二元算子
// (add/mul 等)没有 F32(src0) + F16(src1) → F32 路径,把 F16 权重喂给这类算子前
// 需要上转;mul_mat/conv_transpose_1d/get_rows 等算子原生支持 F16 权重,无需上转。
// 已是 F32 的张量原样返回,不产生额外图节点。
inline ggml_tensor* to_f32(ggml_context* ctx, ggml_tensor* tensor) {
    if (tensor == nullptr || tensor->type == GGML_TYPE_F32) {
        return tensor;
    }
    return ggml_cast(ctx, tensor, GGML_TYPE_F32);
}

// =============================================================================
// KV cache F16 块搬运
// =============================================================================

// KV cache 为 F16 常驻（backend set/get 只搬原始字节），工具层按 (l,h) 切片
// 对 cache 做线性搬运时，F32 侧数据（npz golden / 对拍缓冲）需经内存转换。
// 基座 traits 只挂 from_float_ref（F16 = ggml_fp32_to_fp16_row），语义即
// 单线程 from_float，工具层一次性小块转换足够。
inline void f32_to_f16_buf(void* dst_f16, const float* src, size_t n) {
    ggml_get_type_traits(GGML_TYPE_F16)
        ->from_float_ref(src, static_cast<ggml_fp16_t*>(dst_f16), static_cast<int64_t>(n));
}

inline void f16_to_f32_buf(float* dst, const void* src_f16, size_t n) {
    ggml_get_type_traits(GGML_TYPE_F16)
        ->to_float(static_cast<const ggml_fp16_t*>(src_f16), dst, static_cast<int64_t>(n));
}

// =============================================================================
// Error Handling
// =============================================================================

enum class ErrorCode {
    Success = 0,
    InvalidArgument,
    OutOfMemory,
    FileNotFound,
    InvalidFormat,
    BackendError,
    NotImplemented,
};

class Error : public std::runtime_error {
   public:
    explicit Error(ErrorCode code, const std::string& message)
        : std::runtime_error(message), code_(code) {}

    ErrorCode code() const {
        return code_;
    }

   private:
    ErrorCode code_;
};

// =============================================================================
// Memory Utilities
// =============================================================================

/**
 * @brief Calculate context memory size for given tensor count
 *
 * Following GGML best practice: context only stores metadata, not tensor data.
 * Size = n_tensors * ggml_tensor_overhead() + ggml_graph_overhead() + margin
 */
inline size_t calc_context_size(int n_tensors, int max_nodes = 0) {
    size_t size = 0;
    size += n_tensors * ggml_tensor_overhead();
    if (max_nodes > 0) {
        size += ggml_graph_overhead_custom(max_nodes, false);
    } else {
        // Default to GGML_DEFAULT_GRAPH_SIZE for graph contexts
        size += ggml_graph_overhead();  // Uses GGML_DEFAULT_GRAPH_SIZE
    }
    size += 1024;  // Safety margin
    return size;
}

}  // namespace voxcpm

#endif  // VOXCPM_COMMON_H
