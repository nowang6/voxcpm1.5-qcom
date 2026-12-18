/**
 * @file backend.h
 * @brief VoxCPM Backend Abstraction
 *
 * Encapsulates GGML backend and buffer management following best practices:
 * - no_alloc=true mode for all contexts (context stores metadata only)
 * - Graph allocator management for compute buffers
 */

#ifndef VOXCPM_BACKEND_H
#define VOXCPM_BACKEND_H

#include "common.h"

namespace voxcpm {

/**
 * @brief GGML Backend Wrapper
 *
 * This class encapsulates GGML backend operations following best practices:
 * - Uses no_alloc=true for all context creation
 * - Provides graph allocator management for compute buffers
 * - Handles data transfer between host and device
 *
 * Weights stay in their own buffer owned by VoxCPMWeightStore; this class only
 * owns the compute arena.
 *
 * Thread Safety: Each instance manages its own resources independently.
 */
class VoxCPMBackend {
   public:
    // =========================================================================
    // Construction / Destruction
    // =========================================================================

    /**
     * @brief Construct a backend
     * @param n_threads Number of threads for CPU backend
     */
    explicit VoxCPMBackend(int n_threads = 4);

    ~VoxCPMBackend();

    // Non-copyable
    VoxCPMBackend(const VoxCPMBackend&) = delete;
    VoxCPMBackend& operator=(const VoxCPMBackend&) = delete;

    // Movable
    VoxCPMBackend(VoxCPMBackend&& other) noexcept;
    VoxCPMBackend& operator=(VoxCPMBackend&& other) noexcept;

    // =========================================================================
    // Graph Allocator
    // =========================================================================

    /**
     * @brief Initialize graph allocator
     */
    void init_allocator();

    /**
     * @brief Reserve compute memory for worst-case graph
     * @param graph Maximum size graph
     * @param stage Optional stage label for allocator debug logs
     *
     * Pre-allocates memory to avoid runtime allocations during inference.
     */
    void reserve_compute_memory(ggml_cgraph* graph, const char* stage = nullptr);

    /**
     * @brief Allocate memory for a compute graph
     * @param graph Compute graph
     * @param stage Optional stage label for allocator debug logs
     */
    void alloc_graph(ggml_cgraph* graph, const char* stage = nullptr);

    // =========================================================================
    // Graph Execution
    // =========================================================================

    /**
     * @brief Execute a compute graph
     * @param graph Compute graph
     * @return Status code
     */
    ggml_status compute(ggml_cgraph* graph);

    /**
     * @brief 画像路径挂节点级 eval callback（VOXCPM_PROFILE_OPS）
     *
     * 挂载后各图改走单 CPU backend 的 ggml_backend_sched（节点级回调由 sched
     * 逐节点触发），否则走 gallocr 路径。必须在 reserve_compute_memory 之前调用。
     */
    void set_eval_callback(ggml_backend_sched_eval_callback cb, void* user_data);

    // =========================================================================
    // Data Transfer
    // =========================================================================

    /**
     * @brief Set tensor data from host memory
     * @param tensor Destination tensor
     * @param data Source data
     * @param offset Byte offset in tensor
     * @param size Number of bytes to copy
     */
    void tensor_set(ggml_tensor* tensor, const void* data, size_t offset, size_t size);

    /**
     * @brief Set full tensor data from host memory
     * @param tensor Destination tensor
     * @param data Source data
     */
    void tensor_set(ggml_tensor* tensor, const void* data) {
        tensor_set(tensor, data, 0, ggml_nbytes(tensor));
    }

    /**
     * @brief Get tensor data to host memory
     * @param tensor Source tensor
     * @param data Destination buffer
     * @param offset Byte offset in tensor
     * @param size Number of bytes to copy
     */
    void tensor_get(const ggml_tensor* tensor, void* data, size_t offset, size_t size);

    /**
     * @brief Get full tensor data to host memory
     * @param tensor Source tensor
     * @param data Destination buffer
     */
    void tensor_get(const ggml_tensor* tensor, void* data) {
        tensor_get(tensor, data, 0, ggml_nbytes(tensor));
    }

    /**
     * @brief Copy tensor data between backend-resident tensors
     * @param src Source tensor
     * @param dst Destination tensor
     */
    void tensor_copy(ggml_tensor* src, ggml_tensor* dst);

    // =========================================================================
    // Utilities
    // =========================================================================

    /**
     * @brief Check if buffer is host-accessible
     * @param buffer Buffer to check
     * @return true if buffer can be accessed directly via pointer
     */
    bool is_host_buffer(ggml_backend_buffer_t buffer) const;

    /**
     * @brief Get number of threads
     */
    int n_threads() const {
        return n_threads_;
    }
    void set_n_threads(int n_threads);  // 仅在没有图执行时调用

    /**
     * @brief Get raw backend handle
     */
    ggml_backend_t raw_backend() const {
        return backend_;
    }

    /**
     * @brief Get buffer type for this backend
     */
    ggml_backend_buffer_type_t buffer_type() const;

    /**
     * @brief CPU repack buffer type（ggml-cpu REPACK extra buft）
     *
     * 权重落此 buft 后 mul_mat 走 I8MM GEMM kernel（q8_0_4x8 / q4_0_8x8，
     * 要求编译期 __ARM_FEATURE_MATMUL_INT8，即 GGML_CPU_ARM_ARCH 含 +i8mm）。
     * @return repack buft；无 extra bufts 时返回 nullptr
     */
    ggml_backend_buffer_type_t cpu_repack_buffer_type() const;

    /**
     * @brief Get current compute arena size in bytes
     */
    size_t compute_buffer_size() const;

    /**
     * @brief Get active backend name
     */
    const char* backend_name() const {
        return backend_name_.c_str();
    }

    /**
     * @brief Get active backend description
     */
    const char* backend_description() const {
        return backend_description_.c_str();
    }

   private:
    int n_threads_;
    ggml_backend_t backend_;                              // CPU backend
    ggml_gallocr_t gallocr_;                              // CPU-only 计算缓冲
    ggml_backend_sched_eval_callback eval_cb_ = nullptr;  // 节点级画像回调（可空）
    struct SchedEntry {
        ggml_cgraph* graph;  // 绑定的计算图（reserve 时确定，指针即身份）
        ggml_backend_sched_t sched;
    };
    std::vector<SchedEntry> sched_entries_;         // LRU（尾部最新使用）
    static constexpr size_t kMaxSchedEntries = 16;  // 超出淘汰最久未用
    void* eval_cb_user_data_ = nullptr;
    bool allocator_logging_enabled_ = false;
    std::string backend_name_;
    std::string backend_description_;

    /**
     * 取 graph 绑定的 sched（无则创建并 alloc），并将其移到 LRU 尾部。
     * sched 按图绑定，避免跨图复用同一 sched 时用错 buffer。
     */
    ggml_backend_sched_t sched_for(ggml_cgraph* graph);
};

}  // namespace voxcpm

#endif  // VOXCPM_BACKEND_H
