/**
 * @file dit-matmul-trace.cpp
 * @brief DiT 五列内核逐线程采样实现
 *
 * 热路径约束：begin_task/end_task 不加锁、不打印、不分配内存；每个 ith 独占
 * 一个 64 字节对齐的 ThreadBuffer 与预分配采样数组。所有线程使用同一
 * steady_clock 时间基准。
 */

#include "dit-matmul-trace.h"

#if defined(VOXCPM_DIT_THREAD_TRACE)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <new>

#if defined(__linux__)
#include <sched.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#endif

namespace voxcpm {
namespace {

// 每个线程独占 64 字节，避免 count/capacity/samples 指针与其他线程发生伪共享。
struct alignas(64) ThreadBuffer {
    std::atomic<uint32_t> count{0};
    uint32_t capacity = 0;
    DitThreadTraceSample* samples = nullptr;
    char pad[64 - sizeof(std::atomic<uint32_t>) - sizeof(uint32_t) - sizeof(DitThreadTraceSample*)];
};
static_assert(sizeof(ThreadBuffer) == 64, "ThreadBuffer 必须恰好占一个缓存行");

struct TraceState {
    std::atomic<bool> enabled{false};
    std::atomic<bool> active{false};
    std::atomic<uint64_t> run{0};
    std::atomic<int32_t> patch{0};
    std::atomic<uint64_t> call_seq{0};
    std::atomic<uint64_t> dropped{0};
    std::atomic<uint64_t> active_calls{0};
    int n_threads = 0;
    int sample_every = 1;
    int max_calls = 0;
    std::string csv_path;
    std::unique_ptr<ThreadBuffer[]> buffers;
};

TraceState& state() {
    static TraceState s;
    return s;
}

int64_t now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

int current_cpu() {
    // Android bionic 与 glibc 都提供 sched_getcpu；返回 -1 表示未知，分析时
    // 必须单列，不能当作"无迁移"或"绑核成功"（审查意见 #2）。
#if defined(__linux__)
    return sched_getcpu();
#else
    return -1;
#endif
}

int current_tid() {
#if defined(__linux__)
    // TID 在线程生命周期内不变，缓存以降低逐记录采样开销。
    thread_local const int tid = static_cast<int>(syscall(SYS_gettid));
    return tid;
#else
    return -1;
#endif
}

}  // namespace

bool dit_thread_trace_enable(const DitThreadTraceConfig& cfg) {
    auto& s = state();
    dit_thread_trace_disable();
    if (cfg.n_threads <= 0 || cfg.n_threads > 64) return false;
    s.n_threads = cfg.n_threads;
    s.sample_every = std::max(1, cfg.sample_every);
    s.max_calls = std::max(0, cfg.max_calls);
    s.csv_path = cfg.csv_path;
    const size_t cap = std::max<size_t>(1, cfg.max_samples_per_thread);
    s.buffers.reset(new (std::nothrow) ThreadBuffer[static_cast<size_t>(s.n_threads)]);
    if (!s.buffers) return false;
    for (int i = 0; i < s.n_threads; ++i) {
        ThreadBuffer& b = s.buffers[i];
        const size_t bytes = ((cap * sizeof(DitThreadTraceSample) + 63) / 64) * 64;
        void* p = nullptr;
        if (posix_memalign(&p, 64, bytes) != 0 || p == nullptr) {
            dit_thread_trace_disable();
            return false;
        }
        b.samples = static_cast<DitThreadTraceSample*>(p);
        b.capacity = static_cast<uint32_t>(cap);
        b.count.store(0, std::memory_order_relaxed);
    }
    s.enabled.store(true, std::memory_order_release);
    return true;
}

void dit_thread_trace_disable() {
    auto& s = state();
    s.enabled.store(false, std::memory_order_release);
    s.active.store(false, std::memory_order_release);
    if (s.buffers) {
        for (int i = 0; i < s.n_threads; ++i) std::free(s.buffers[i].samples);
        s.buffers.reset();
    }
    s.n_threads = 0;
}

bool dit_thread_trace_enabled() {
    return state().enabled.load(std::memory_order_relaxed);
}

void dit_thread_trace_begin_call(uint64_t run, int patch) {
    auto& s = state();
    if (!s.enabled.load(std::memory_order_relaxed)) return;
    s.run.store(run, std::memory_order_relaxed);
    s.patch.store(patch, std::memory_order_relaxed);
    const uint64_t seq = s.call_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    bool active = (s.sample_every <= 1) || (seq % static_cast<uint64_t>(s.sample_every) == 0);
    if (s.max_calls > 0 && seq > static_cast<uint64_t>(s.max_calls)) active = false;
    if (active) {
        s.active_calls.fetch_add(1, std::memory_order_relaxed);
    }
    s.active.store(active, std::memory_order_release);
}

void dit_thread_trace_end_call() {
    auto& s = state();
    if (!s.enabled.load(std::memory_order_relaxed)) return;
    s.active.store(false, std::memory_order_release);
}

DitThreadTraceSample* dit_thread_trace_begin_task(int ith, int nth, const ggml_tensor* dst, const void* node_info) {
    auto& s = state();
    if (!s.enabled.load(std::memory_order_relaxed) || !s.active.load(std::memory_order_acquire)) return nullptr;
    if (ith < 0 || ith >= s.n_threads) return nullptr;
    ThreadBuffer& b = s.buffers[ith];
    // CAS 封顶，避免缓冲区满后 count 无界增长回绕。
    uint32_t idx = b.count.load(std::memory_order_relaxed);
    for (;;) {
        if (idx >= b.capacity) {
            s.dropped.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        const uint32_t next = idx + 1;
        if (b.count.compare_exchange_weak(idx, next, std::memory_order_relaxed, std::memory_order_relaxed)) break;
    }
    DitThreadTraceSample& r = b.samples[idx];
    const auto* ni = static_cast<const DitMatmulNodeInfo*>(node_info);
    r.run = s.run.load(std::memory_order_relaxed);
    r.patch = s.patch.load(std::memory_order_relaxed);
    r.node = ni != nullptr ? ni->node_id : -1;
    r.k = dst != nullptr && dst->src[0] != nullptr ? static_cast<int32_t>(dst->src[0]->ne[0]) : 0;
    r.m = dst != nullptr ? static_cast<int32_t>(dst->ne[0]) : 0;
    r.ith = ith;
    r.nth = nth;
    r.tid = current_tid();
    r.cpu_begin = current_cpu();
    // 行区间由 end_task 写入实际值（均分或按核加权）。
    r.row_begin = 0;
    r.row_end = 0;
    r.t_begin_ns = now_ns();
    r.t_end_ns = 0;
    r.cpu_end = -1;
    return &r;
}

void dit_thread_trace_end_task(DitThreadTraceSample* rec, int64_t row_begin, int64_t row_end) {
    if (rec == nullptr) return;
    rec->t_end_ns = now_ns();
    rec->cpu_end = current_cpu();
    rec->row_begin = row_begin;
    rec->row_end = row_end;
}

void dit_thread_trace_copy_samples(std::vector<DitThreadTraceSample>& out) {
    auto& s = state();
    out.clear();
    if (!s.buffers) return;
    for (int i = 0; i < s.n_threads; ++i) {
        const ThreadBuffer& b = s.buffers[i];
        const uint32_t n = std::min<uint32_t>(b.count.load(std::memory_order_relaxed), b.capacity);
        out.insert(out.end(), b.samples, b.samples + n);
    }
}

DitThreadTraceStats dit_thread_trace_stats() {
    auto& s = state();
    DitThreadTraceStats st;
    st.calls = s.call_seq.load(std::memory_order_relaxed);
    st.active_calls = s.active_calls.load(std::memory_order_relaxed);
    st.dropped = s.dropped.load(std::memory_order_relaxed);
    st.n_threads = s.n_threads;
    if (s.buffers) {
        for (int i = 0; i < s.n_threads; ++i) {
            const ThreadBuffer& b = s.buffers[i];
            st.samples += std::min<uint32_t>(b.count.load(std::memory_order_relaxed), b.capacity);
        }
    }
    return st;
}

void dit_thread_trace_write_csv() {
    auto& s = state();
    if (s.csv_path.empty()) return;
    std::vector<DitThreadTraceSample> samples;
    dit_thread_trace_copy_samples(samples);
    std::sort(samples.begin(), samples.end(), [](const DitThreadTraceSample& a, const DitThreadTraceSample& b) {
        if (a.run != b.run) return a.run < b.run;
        if (a.patch != b.patch) return a.patch < b.patch;
        if (a.node != b.node) return a.node < b.node;
        return a.ith < b.ith;
    });
    std::ofstream out(s.csv_path, std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "[dit-trace] 无法写出 CSV: %s\n", s.csv_path.c_str());
        return;
    }
    out << "run,patch,node,k,m,ith,nth,tid,cpu_begin,cpu_end,row_begin,row_end,t_begin_ns,t_end_ns\n";
    for (const auto& r : samples) {
        out << r.run << ',' << r.patch << ',' << r.node << ',' << r.k << ',' << r.m << ',' << r.ith << ',' << r.nth
            << ',' << r.tid << ',' << r.cpu_begin << ',' << r.cpu_end << ',' << r.row_begin << ',' << r.row_end << ','
            << r.t_begin_ns << ',' << r.t_end_ns << '\n';
    }
    out.flush();
}

}  // namespace voxcpm

#endif  // VOXCPM_DIT_THREAD_TRACE
