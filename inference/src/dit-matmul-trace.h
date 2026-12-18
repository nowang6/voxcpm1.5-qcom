#pragma once

/**
 * @file dit-matmul-trace.h
 * @brief DiT 五列内核的逐线程诊断采样
 *
 * 仅在诊断构建（VOXCPM_DIT_THREAD_TRACE=1）中启用。每个线程写独占、按缓存行
 * 对齐的预分配记录；采样热路径内不加锁、不打印、不分配内存。所有时间戳使用
 * 同一 steady_clock。
 *
 * 记录按 run / patch / 静态节点编号 / 线程号配对，避免按时间猜测同一次调用。
 * 起止 CPU 不同的样本由分析脚本单列；完成偏差只能估算等待，不能当作真实
 * barrier 时间。
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ggml.h"

namespace voxcpm {

// 每条采样记录（热路径内写入，不动态分配）。
struct DitThreadTraceSample {
    uint64_t run;
    int32_t patch;
    int32_t node;  // dit_mul_mat 图构建时分配的静态节点编号
    int32_t k;
    int32_t m;
    int32_t ith;
    int32_t nth;
    int32_t tid;
    int32_t cpu_begin;
    int32_t cpu_end;
    int64_t row_begin;  // 实际计算的输出行区间（均分或按核加权）
    int64_t row_end;
    int64_t t_begin_ns;
    int64_t t_end_ns;
};

// dit_mul_mat 在图构建时写入 custom op 的 userdata。
struct DitMatmulNodeInfo {
    int32_t node_id;
    int32_t k;
    int32_t m;
};

struct DitThreadTraceConfig {
    std::string csv_path;
    int n_threads = 3;
    size_t max_samples_per_thread = 1u << 16;
    int sample_every = 1;  // 1 = 每次图调用都采样；N = 每 N 次采样 1 次
    int max_calls = 0;     // 0 = 不限制；>0 时仅前 max_calls 次图调用采样
};

struct DitThreadTraceStats {
    uint64_t calls = 0;         // begin_call 总次数
    uint64_t active_calls = 0;  // 实际采样的图调用次数
    uint64_t samples = 0;       // 已写入的记录数
    uint64_t dropped = 0;       // 缓冲区不足丢弃的记录数
    int n_threads = 0;
};

// 以下函数在 VOXCPM_DIT_THREAD_TRACE 未定义时全部是空实现，生产构建无采样
// 调用、无全局节点注册表。诊断构建由 CMake 打开宏并提供真实实现。
#if defined(VOXCPM_DIT_THREAD_TRACE)
// 配置并启用采样。失败返回 false（调用方决定是否降级为无采样）。
bool dit_thread_trace_enable(const DitThreadTraceConfig& cfg);
void dit_thread_trace_disable();
bool dit_thread_trace_enabled();

// 每次 backend.compute(图) 前调用；run/patch 写入该次调用的所有线程记录。
void dit_thread_trace_begin_call(uint64_t run, int patch);
// compute 返回后调用（当前实现仅清除 active 标志；记录留在内存中）。
void dit_thread_trace_end_call();

// 将已采集记录按 run/patch/node/ith 排序写出 CSV。可在整轮结束后调用一次。
void dit_thread_trace_write_csv();
DitThreadTraceStats dit_thread_trace_stats();
void dit_thread_trace_copy_samples(std::vector<DitThreadTraceSample>& out);

// 以下两个函数仅供 dit_mul_mat 的 custom op task 调用。
// 返回 nullptr 表示本次调用未采样（未启用 / 非采样轮 / 缓冲区满）。
DitThreadTraceSample* dit_thread_trace_begin_task(int ith, int nth, const ggml_tensor* dst, const void* node_info);
// row_begin/row_end 为该线程实际计算的输出行区间（均分或按核加权）。
void dit_thread_trace_end_task(DitThreadTraceSample* rec, int64_t row_begin, int64_t row_end);

#else

inline bool dit_thread_trace_enable(const DitThreadTraceConfig&) {
    return false;
}
inline void dit_thread_trace_disable() {}
inline bool dit_thread_trace_enabled() {
    return false;
}
inline void dit_thread_trace_begin_call(uint64_t, int) {}
inline void dit_thread_trace_end_call() {}
inline void dit_thread_trace_write_csv() {}
inline DitThreadTraceStats dit_thread_trace_stats() {
    return DitThreadTraceStats{};
}
inline void dit_thread_trace_copy_samples(std::vector<DitThreadTraceSample>&) {}
inline DitThreadTraceSample* dit_thread_trace_begin_task(int, int, const ggml_tensor*, const void*) {
    return nullptr;
}
inline void dit_thread_trace_end_task(DitThreadTraceSample*, int64_t, int64_t) {}
#endif

}  // namespace voxcpm
