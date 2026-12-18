/**
 * @file backend.cpp
 * @brief VoxCPM Backend Implementation
 */

#include "voxcpm/backend.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <utility>

#include "ggml-cpu.h"
#include "ggml-impl.h"  // ggml_cgraph 完整定义（n_nodes/n_leafs）

namespace voxcpm {

namespace {

std::string to_lower_copy(const char* value) {
    std::string result = value ? value : "";
    std::transform(result.begin(), result.end(), result.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return result;
}

bool env_flag_enabled(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') {
        return false;
    }

    const std::string value = to_lower_copy(raw);
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

std::string format_mib(size_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MiB";
    return oss.str();
}

// extra bufts 不在 device iface，经 reg proc_address 获取（ggml-cpu 以
// "REPACK" 命名其 extra buft）。
ggml_backend_buffer_type_t find_repack_buft(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return nullptr;
    }
    auto get_extra =
        (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (get_extra == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_type_t* extra = get_extra(dev);
    if (extra == nullptr) {
        return nullptr;
    }
    for (int i = 0; extra[i] != nullptr; ++i) {
        const char* n = ggml_backend_buft_name(extra[i]);
        if (n != nullptr && std::strstr(n, "REPACK") != nullptr) {
            return extra[i];
        }
    }
    return nullptr;
}

}  // namespace

// =============================================================================
// Construction / Destruction
// =============================================================================

VoxCPMBackend::VoxCPMBackend(int n_threads)
    : n_threads_(n_threads), backend_(nullptr), gallocr_(nullptr) {
    backend_ = ggml_backend_cpu_init();
    if (!backend_) {
        throw Error(ErrorCode::BackendError, "Failed to initialize CPU backend");
    }
    ggml_backend_cpu_set_n_threads(backend_, n_threads);
    backend_name_ = ggml_backend_name(backend_);
    backend_description_ = "CPU backend";

    allocator_logging_enabled_ = env_flag_enabled("VOXCPM_LOG_ALLOCATOR");
}

VoxCPMBackend::~VoxCPMBackend() {
    // Free schedulers（画像路径按图绑定的 LRU 表）
    for (auto& e : sched_entries_) {
        if (e.sched) ggml_backend_sched_free(e.sched);
    }
    sched_entries_.clear();

    // Free allocator
    if (gallocr_) {
        ggml_gallocr_free(gallocr_);
    }

    // Free backend
    if (backend_) {
        ggml_backend_free(backend_);
    }
}

VoxCPMBackend::VoxCPMBackend(VoxCPMBackend&& other) noexcept
    : n_threads_(other.n_threads_),
      backend_(other.backend_),
      gallocr_(other.gallocr_),
      eval_cb_(other.eval_cb_),
      sched_entries_(std::move(other.sched_entries_)),
      eval_cb_user_data_(other.eval_cb_user_data_),
      allocator_logging_enabled_(other.allocator_logging_enabled_),
      backend_name_(std::move(other.backend_name_)),
      backend_description_(std::move(other.backend_description_)) {
    other.backend_ = nullptr;
    other.gallocr_ = nullptr;
    other.eval_cb_ = nullptr;
    other.eval_cb_user_data_ = nullptr;
}

VoxCPMBackend& VoxCPMBackend::operator=(VoxCPMBackend&& other) noexcept {
    if (this != &other) {
        // Free current resources
        for (auto& e : sched_entries_) {
            if (e.sched) ggml_backend_sched_free(e.sched);
        }
        sched_entries_.clear();
        if (gallocr_) ggml_gallocr_free(gallocr_);
        if (backend_) ggml_backend_free(backend_);

        // Move from other
        n_threads_ = other.n_threads_;
        backend_ = other.backend_;
        gallocr_ = other.gallocr_;
        eval_cb_ = other.eval_cb_;
        sched_entries_ = std::move(other.sched_entries_);
        eval_cb_user_data_ = other.eval_cb_user_data_;
        allocator_logging_enabled_ = other.allocator_logging_enabled_;
        backend_name_ = std::move(other.backend_name_);
        backend_description_ = std::move(other.backend_description_);

        other.backend_ = nullptr;
        other.gallocr_ = nullptr;
        other.eval_cb_ = nullptr;
        other.eval_cb_user_data_ = nullptr;
    }
    return *this;
}

// =============================================================================
// Graph Allocator
// =============================================================================

void VoxCPMBackend::init_allocator() {
    if (gallocr_) {
        ggml_gallocr_free(gallocr_);
    }
    gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    if (!gallocr_) {
        throw Error(ErrorCode::OutOfMemory, "Failed to create graph allocator");
    }
}

ggml_backend_sched_t VoxCPMBackend::sched_for(ggml_cgraph* graph) {
    // LRU 查找（尾部最新使用）
    for (auto it = sched_entries_.rbegin(); it != sched_entries_.rend(); ++it) {
        if (it->graph == graph && it->sched != nullptr) {
            SchedEntry entry = *it;
            sched_entries_.erase(std::next(it).base());
            sched_entries_.push_back(entry);
            return sched_entries_.back().sched;
        }
    }

    // 新建绑定。graph_size 决定 sched 内部 hash_set 容量，须留足余量
    // （split_graph 会记录节点/叶子之外的视图与中间张量），不足时
    // ggml_hash_find 会直接 abort
    const int graph_size = 4 * static_cast<int>(graph->n_nodes + graph->n_leafs) + 512;
    ggml_backend_t backends[1] = {backend_};
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, graph_size,
                                                        /*parallel=*/false, /*op_offload=*/false);
    if (sched == nullptr) {
        throw Error(ErrorCode::OutOfMemory, "Failed to create scheduler");
    }
    // 画像钩子（VOXCPM_PROFILE_OPS）
    if (eval_cb_ != nullptr) {
        ggml_backend_sched_set_eval_callback(sched, eval_cb_, eval_cb_user_data_);
    }
    // 只 split 一次（alloc_graph = split_graph + gallocr alloc）。不能先
    // reserve 再 alloc_graph：reserve 内部的 split_graph 会就地改写用户图的
    // node->src，末尾的 sched_reset 又清空 tensor_copies 映射；随后
    // alloc_graph 的第二次 split 看到的是已改写的图，split->n_inputs 全部
    // 为 0（Stage 6 定位）。gallocr 未显式 reserve 时，alloc_splits 内部会
    // 自动 reserve_n 再分配。
    if (!ggml_backend_sched_alloc_graph(sched, graph)) {
        ggml_backend_sched_free(sched);
        throw Error(ErrorCode::OutOfMemory, "Failed to allocate scheduler graph");
    }

    // 容量淘汰：超出上限淘汰最久未用的绑定（其输出早已 tensor_get 到 host，
    // 释放安全）。只有图 ctx 与进程同生命周期的图才允许入表（mu/dit/
    // feat/vae/prefill）。
    while (sched_entries_.size() >= kMaxSchedEntries) {
        if (sched_entries_.front().sched) {
            ggml_backend_sched_free(sched_entries_.front().sched);
        }
        sched_entries_.erase(sched_entries_.begin());
    }
    sched_entries_.push_back(SchedEntry{graph, sched});
    return sched;
}

void VoxCPMBackend::reserve_compute_memory(ggml_cgraph* graph, const char* stage) {
    if (eval_cb_ != nullptr) {
        // 画像路径：sched 按图绑定，alloc 在此一次完成
        sched_for(graph);
        if (allocator_logging_enabled_) {
            std::cerr << "[allocator] action=sched-reserve"
                      << " stage=" << (stage ? stage : "(unnamed)") << "\n";
        }
        return;
    }
    if (!gallocr_) {
        init_allocator();
    }
    const size_t before = compute_buffer_size();
    ggml_gallocr_reserve(gallocr_, graph);
    if (allocator_logging_enabled_) {
        const size_t after = compute_buffer_size();
        std::cerr << "[allocator] action=reserve"
                  << " stage=" << (stage ? stage : "(unnamed)") << " before=" << format_mib(before)
                  << " after=" << format_mib(after) << " delta=" << format_mib(after >= before ? after - before : 0)
                  << "\n";
    }
}

void VoxCPMBackend::alloc_graph(ggml_cgraph* graph, const char* stage) {
    if (eval_cb_ != nullptr) {
        // sched 路径：图张量在首次 sched_graph_compute 时分配（v0.22 语义），
        // 无需独立 alloc 步骤
        (void)stage;
        return;
    }
    if (!gallocr_) {
        init_allocator();
    }
    const size_t before = compute_buffer_size();
    ggml_gallocr_alloc_graph(gallocr_, graph);
    if (allocator_logging_enabled_) {
        const size_t after = compute_buffer_size();
        std::cerr << "[allocator] action=alloc"
                  << " stage=" << (stage ? stage : "(unnamed)") << " before=" << format_mib(before)
                  << " after=" << format_mib(after) << " delta=" << format_mib(after >= before ? after - before : 0)
                  << "\n";
    }
}

// =============================================================================
// Graph Execution
// =============================================================================

void VoxCPMBackend::set_n_threads(int n_threads) {
    if (n_threads < 1) throw Error(ErrorCode::BackendError, "CPU threads must be positive");
    ggml_backend_cpu_set_n_threads(backend_, n_threads);
    n_threads_ = n_threads;
}

ggml_status VoxCPMBackend::compute(ggml_cgraph* graph) {
    if (eval_cb_ != nullptr) {
        // 画像路径：sched 按图绑定（reserve_compute_memory 时建立）
        ggml_backend_sched_t sched = nullptr;
        for (const auto& e : sched_entries_) {
            if (e.graph == graph && e.sched != nullptr) {
                sched = e.sched;
                break;
            }
        }
        if (sched == nullptr) {
            throw Error(ErrorCode::BackendError, "compute before reserve_compute_memory");
        }
        const ggml_status status = ggml_backend_sched_graph_compute(sched, graph);
        if (env_flag_enabled("VOXCPM_LOG_SCHED")) {
            std::cerr << "[sched] n_splits=" << ggml_backend_sched_get_n_splits(sched) << " n_nodes=" << graph->n_nodes
                      << "\n";
        }
        return status;
    }
    return ggml_backend_graph_compute(backend_, graph);
}

void VoxCPMBackend::set_eval_callback(ggml_backend_sched_eval_callback cb, void* user_data) {
    eval_cb_ = cb;
    eval_cb_user_data_ = user_data;
}

// =============================================================================
// Data Transfer
// =============================================================================

void VoxCPMBackend::tensor_set(ggml_tensor* tensor, const void* data, size_t offset, size_t size) {
    if (!tensor) {
        throw Error(ErrorCode::BackendError, "tensor_set received a null tensor");
    }
    if (!data && size > 0) {
        throw Error(ErrorCode::BackendError, "tensor_set received a null data pointer");
    }
    const size_t tensor_bytes = ggml_nbytes(tensor);
    if (offset > tensor_bytes || size > tensor_bytes - offset) {
        std::ostringstream oss;
        oss << "tensor_set overflow for tensor '" << tensor->name << "': tensor_bytes=" << tensor_bytes
            << ", offset=" << offset << ", size=" << size;
        throw Error(ErrorCode::BackendError, oss.str());
    }
    if (tensor->buffer == nullptr || tensor->data == nullptr) {
        std::ostringstream oss;
        oss << "tensor_set target is not allocated for tensor '" << tensor->name << "': buffer=" << tensor->buffer
            << ", data=" << tensor->data << ", tensor_bytes=" << tensor_bytes;
        throw Error(ErrorCode::BackendError, oss.str());
    }

    ggml_backend_tensor_set(tensor, data, offset, size);
}

void VoxCPMBackend::tensor_get(const ggml_tensor* tensor, void* data, size_t offset, size_t size) {
    ggml_backend_tensor_get(tensor, data, offset, size);
}

void VoxCPMBackend::tensor_copy(ggml_tensor* src, ggml_tensor* dst) {
    ggml_backend_tensor_copy(src, dst);
}

// =============================================================================
// Utilities
// =============================================================================

bool VoxCPMBackend::is_host_buffer(ggml_backend_buffer_t buffer) const {
    return ggml_backend_buffer_is_host(buffer);
}

ggml_backend_buffer_type_t VoxCPMBackend::buffer_type() const {
    return ggml_backend_get_default_buffer_type(backend_);
}

ggml_backend_buffer_type_t VoxCPMBackend::cpu_repack_buffer_type() const {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
    if (dev == nullptr) {
        return nullptr;
    }
    return find_repack_buft(dev);
}

size_t VoxCPMBackend::compute_buffer_size() const {
    size_t total = 0;
    if (gallocr_) {
        total += ggml_gallocr_get_buffer_size(gallocr_, 0);
    }
    return total;
}

}  // namespace voxcpm
