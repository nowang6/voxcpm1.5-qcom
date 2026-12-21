// quant_kernel —— 浮点转换与按行并行量化（实现自 quantize.cpp 原样抽出）

#include "quant_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <thread>

namespace voxcpm {
namespace quant_kernel {

bool convert_tensor_to_f32(const ggml_tensor* tensor, std::vector<float>* dst) {
    if (!tensor || !dst) {
        return false;
    }

    const int64_t ne = ggml_nelements(tensor);
    if (ne < 0) {
        return false;
    }

    dst->resize(static_cast<size_t>(ne));
    if (tensor->type == GGML_TYPE_F32) {
        std::memcpy(dst->data(), tensor->data, static_cast<size_t>(ne) * sizeof(float));
        return true;
    }
    if (tensor->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t*>(tensor->data), dst->data(), ne);
        return true;
    }
    if (tensor->type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t*>(tensor->data), dst->data(), ne);
        return true;
    }

    return false;
}

bool convert_f32_to_type(const std::vector<float>& src, ggml_type dst_type, std::vector<uint8_t>* dst) {
    if (!dst) {
        return false;
    }

    if (dst_type == GGML_TYPE_F32) {
        dst->resize(src.size() * sizeof(float));
        std::memcpy(dst->data(), src.data(), dst->size());
        return true;
    }
    if (dst_type == GGML_TYPE_F16) {
        dst->resize(src.size() * sizeof(ggml_fp16_t));
        ggml_fp32_to_fp16_row(src.data(), reinterpret_cast<ggml_fp16_t*>(dst->data()),
                              static_cast<int64_t>(src.size()));
        return true;
    }
    return false;
}

bool quantize_rows_parallel(ggml_type dst_type, const std::vector<float>& src, int64_t n_rows, int64_t n_per_row,
                            int n_threads, std::vector<uint8_t>* dst) {
    if (!dst || n_rows < 0 || n_per_row <= 0 || !ggml_is_quantized(dst_type)) {
        return false;
    }

    // ggml 的块校验无法发现量化时已经被舍入成整数的 NaN。
    if (src.size() % n_per_row != 0 || src.size() / n_per_row != static_cast<size_t>(n_rows) ||
        n_per_row % ggml_blck_size(dst_type) != 0 ||
        !std::all_of(src.begin(), src.end(), [](float x) { return std::isfinite(x); })) {
        return false;
    }

    const size_t total_size = ggml_row_size(dst_type, n_per_row) * static_cast<size_t>(n_rows);
    dst->assign(total_size, 0);

    const int worker_count = std::max(1, n_threads);
    const int64_t rows_per_chunk = std::max<int64_t>(1, (64 * 1024) / std::max<int64_t>(1, n_per_row));
    std::mutex mutex;
    int64_t next_row = 0;
    bool ok = true;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(std::max(0, worker_count - 1)));

    auto work = [&]() {
        while (true) {
            int64_t first_row = 0;
            int64_t this_rows = 0;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (!ok || next_row >= n_rows) {
                    return;
                }
                first_row = next_row;
                this_rows = std::min<int64_t>(rows_per_chunk, n_rows - next_row);
                next_row += this_rows;
            }

            const size_t written = ggml_quantize_chunk(dst_type, src.data(), dst->data(), first_row * n_per_row,
                                                       this_rows, n_per_row, nullptr);
            const size_t expected = ggml_row_size(dst_type, n_per_row) * static_cast<size_t>(this_rows);
            if (written != expected) {
                std::lock_guard<std::mutex> lock(mutex);
                ok = false;
                return;
            }

            void* row_ptr = dst->data() + ggml_row_size(dst_type, n_per_row) * static_cast<size_t>(first_row);
            if (!ggml_validate_row_data(dst_type, row_ptr, expected)) {
                std::lock_guard<std::mutex> lock(mutex);
                ok = false;
                return;
            }
        }
    };

    for (int i = 1; i < worker_count; ++i) {
        workers.emplace_back(work);
    }
    work();
    for (std::thread& worker : workers) {
        worker.join();
    }

    return ok;
}

}  // namespace quant_kernel
}  // namespace voxcpm
