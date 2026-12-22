/**
 * @file dit-matmul-split.cpp
 * @brief DiT 九列内核的输出行分配实现（接口与并发约定见头文件）
 */

#include "dit-matmul-split.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#include <time.h>
#endif

namespace voxcpm {

namespace {

constexpr int kMaxThreads = kDitRowSplitMaxThreads;
// DiT F16 四种 + Q8 两种（按 K/32、M/4 单独键控）共 6 种；FeatEncoder 五列内核借用同键的
// F16 条目，不占新条目。余量留给后续内核，超出均分。
constexpr int kMaxShapes = 12;
constexpr int kMinWindowCalls = 8;   // 每窗每个线程至少采样的调用数
constexpr int kMaxWindowCalls = 64;  // 时间条件始终不满足时的上限
// 每窗至少跨越的时间。首个 ODE 步内权重尚冷，只按次数计窗会让高频形状整窗落在
// 冷调用上；按时间计窗让高频形状多采到稳态样本，低频形状（每步 1～2 次）仍在
// 8 次后结束。
constexpr uint64_t kMinWindowSpanNs = 10000000ull;
constexpr double kMinGain = 0.02;  // 预计完成时间至少降低 2% 才更换分配
constexpr double kShareLo = 0.5;   // 份额相对 1/nth 的下限
constexpr double kShareHi = 2.0;   // 份额相对 1/nth 的上限
constexpr int kMaxCpu = 62;        // CPU 编号 0～62 各占掩码一位，其余记为未知

constexpr int32_t kEven = static_cast<int32_t>(DitRowSplitState::kEven);
constexpr int32_t kMeasuringEven = static_cast<int32_t>(DitRowSplitState::kMeasuringEven);
constexpr int32_t kWeighted = static_cast<int32_t>(DitRowSplitState::kWeighted);
constexpr int32_t kMeasuringWeighted = static_cast<int32_t>(DitRowSplitState::kMeasuringWeighted);

// 测量窗内每个线程只写自己的槽，对齐 64 字节避免伪共享。
struct alignas(64) ThreadSlot {
    int32_t n_samples = 0;
    bool clock_error = false;
    uint64_t cpu_mask = 0;  // 入口处实测 CPU 的位图
    double ns_per_row[kMaxWindowCalls] = {};
};
static_assert(sizeof(ThreadSlot) == 576, "ThreadSlot 应占整数个缓存行");

// 测试注入的时钟和 CPU 采样，仅在测量路径读取。
DitRowSplitProbe g_probe{};

}  // namespace

// 对外只前向声明：条目仅在本翻译单元内完整，内核通过 DitRowSplitLease 访问。
struct alignas(64) DitRowSplitEntry {
    int32_t k = 0;
    int32_t m = 0;
    std::atomic<int32_t> state{kEven};
    std::atomic<int32_t> nth{0};                 // 测量时的线程数；此后不一致则均分
    std::atomic<uint32_t> calls{0};              // 本窗已完成的线程-调用数
    std::atomic<uint64_t> window_start{0};       // 本窗首次入口的计时读数（ns）
    std::atomic<uint64_t> range[kMaxThreads]{};  // (begin << 32) | end
    ThreadSlot slot[kMaxThreads];
    // 以下由窗尾线程在发布边界前写入，report/status 在图空闲时读取。
    int64_t bounds[kMaxThreads + 1] = {};
    double ns_per_row[kMaxThreads] = {};
    double even_wall_us = 0.0;
    double weighted_wall_us = 0.0;
    int window_calls[2] = {};  // 两窗内每个线程的采样数
    DitRowSplitReason reason = DitRowSplitReason::kNone;
    double gain = 0.0;                    // 最近一窗预计的完成时间降幅
    uint64_t cpu_mask[kMaxThreads] = {};  // 最近一窗各线程入口处实测 CPU 的位图
    char detail[160] = "";
};

namespace {

struct SplitState {
    DitRowSplitMode mode = DitRowSplitMode::kOff;
    bool pin_requested = false;
    int n_entries = 0;  // 图构建期登记的形状数，运行期只读
    DitRowSplitEntry entries[kMaxShapes];
};

SplitState g_split;  // 零初始化的静态存储，无构造守卫

DitRowSplitEntry* find_entry(int k, int64_t n) {
    for (int i = 0; i < g_split.n_entries; ++i) {
        DitRowSplitEntry& e = g_split.entries[i];
        if (e.k == k && static_cast<int64_t>(e.m) == n) return &e;
    }
    return nullptr;
}

void clear_window(DitRowSplitEntry& e) {
    e.calls.store(0, std::memory_order_relaxed);
    e.window_start.store(0, std::memory_order_relaxed);
    for (ThreadSlot& slot : e.slot) {
        slot.n_samples = 0;
        slot.clock_error = false;
        slot.cpu_mask = 0;
    }
}

void reset_entry(DitRowSplitEntry& e) {
    const bool measuring = g_split.mode == DitRowSplitMode::kAuto && g_split.pin_requested;
    e.nth.store(0, std::memory_order_relaxed);
    clear_window(e);
    e.reason = measuring ? DitRowSplitReason::kNone : DitRowSplitReason::kByConfig;
    e.gain = 0.0;
    e.detail[0] = '\0';
    std::fill(e.cpu_mask, e.cpu_mask + kMaxThreads, uint64_t{0});
    e.even_wall_us = 0.0;
    e.weighted_wall_us = 0.0;
    e.window_calls[0] = e.window_calls[1] = 0;
    e.state.store(measuring ? kMeasuringEven : kEven, std::memory_order_release);
}

uint64_t now_ns() {
    if (g_probe.now_ns != nullptr) return g_probe.now_ns(g_probe.ctx);
#if defined(__aarch64__)
    // 系统计数器在各核间一致且用户态可读，比 clock_gettime 少一次 vDSO 调用。
    uint64_t ticks;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(ticks));
    static const double ns_per_tick = [] {
        uint64_t hz = 0;
        __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(hz));
        return hz > 0 ? 1e9 / static_cast<double>(hz) : 0.0;
    }();
    return static_cast<uint64_t>(static_cast<double>(ticks) * ns_per_tick);
#elif defined(CLOCK_MONOTONIC)
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
#else
    return 0;
#endif
}

int current_cpu() {
    if (g_probe.cpu != nullptr) return g_probe.cpu(g_probe.ctx);
#if defined(__linux__) || defined(__ANDROID__)
    return sched_getcpu();
#else
    return -1;
#endif
}

int popcount_u64(uint64_t value) {
    int count = 0;
    for (; value != 0; value &= value - 1) ++count;
    return count;
}

// 样本数不足时返回 0（调用方按无效处理）。
double median(const double* values, int n) {
    const int count = std::min(n, kMaxWindowCalls);
    if (count <= 0) return 0.0;
    double sorted[kMaxWindowCalls];
    std::copy(values, values + count, sorted);
    std::sort(sorted, sorted + count);
    return count % 2 == 1 ? sorted[count / 2] : 0.5 * (sorted[count / 2 - 1] + sorted[count / 2]);
}

uint64_t pack_range(int64_t begin, int64_t end) {
    return (static_cast<uint64_t>(begin) << 32) | static_cast<uint64_t>(end);
}

void publish_bounds(DitRowSplitEntry& e, const int64_t* bounds, int nth) {
    for (int i = 0; i <= nth; ++i) e.bounds[i] = bounds[i];
    for (int i = 0; i < nth; ++i) e.range[i].store(pack_range(bounds[i], bounds[i + 1]), std::memory_order_release);
}

// 窗尾线程检查测量窗内的线程→CPU 映射：每个线程号始终落在同一个 CPU 上，且互不相同。
// 不满足时在 detail 写明原因并返回 false。
bool describe_cpu_mapping(const DitRowSplitEntry& e, int nth, char* detail, size_t size) {
    for (int i = 0; i < nth; ++i) {
        const uint64_t mask = e.slot[i].cpu_mask;
        if ((mask & kDitRowSplitCpuUnknown) != 0) {
            std::snprintf(detail, size, "线程 %d 的 CPU 编号未知", i);
            return false;
        }
        const int count = popcount_u64(mask);
        if (count != 1) {
            std::snprintf(detail, size, "线程 %d 在窗内跨 %d 个 CPU", i, count);
            return false;
        }
    }
    for (int i = 0; i < nth; ++i) {
        for (int j = 0; j < i; ++j) {
            const uint64_t shared = e.slot[i].cpu_mask & e.slot[j].cpu_mask;
            if (shared == 0) continue;
            int cpu = 0;
            for (uint64_t bit = shared; bit > 1; bit >>= 1) ++cpu;
            std::snprintf(detail, size, "线程 %d 与线程 %d 同在 CPU %d", j, i, cpu);
            return false;
        }
    }
    return true;
}

// 窗尾线程调用：此时同次调用的其余线程都已 release，且尚未通过节点屏障。
// 第一窗在均分下测得临时边界；第二窗在临时边界下复测，预计再快 2% 以上才换边界。
void finalize(DitRowSplitEntry& e) {
    const bool first = e.state.load(std::memory_order_relaxed) == kMeasuringEven;
    const int nth = e.nth.load(std::memory_order_relaxed);
    double cost[kMaxThreads] = {};
    int window = 0;
    int valid = 0;
    for (int i = 0; i < nth; ++i) window = std::max(window, e.slot[i].n_samples);
    for (int i = 0; i < nth; ++i) {
        const ThreadSlot& slot = e.slot[i];
        cost[i] = median(slot.ns_per_row, slot.n_samples);
        if (slot.n_samples >= std::max(1, window / 2) && std::isfinite(cost[i]) && cost[i] > 0.0) ++valid;
    }
    DitRowSplitReason reason = DitRowSplitReason::kNone;
    e.detail[0] = '\0';
    e.gain = 0.0;
    int64_t bounds[kMaxThreads + 1] = {};
    double even_wall = 0.0;
    double current_wall = 0.0;  // 当前分配（第一窗为均分）的最慢线程完成时间
    double new_wall = 0.0;      // 按本窗实测行吞吐重新分配后
    bool better = false;
    const bool clock_error = std::any_of(e.slot, e.slot + nth, [](const ThreadSlot& s) { return s.clock_error; });
    if (e.m < nth) {
        reason = DitRowSplitReason::kFewRows;
    } else if (clock_error) {
        reason = DitRowSplitReason::kClockError;
    } else if (!describe_cpu_mapping(e, nth, e.detail, sizeof e.detail)) {
        reason = DitRowSplitReason::kCpuUnstable;
    } else if (window < kMinWindowCalls || valid != nth) {
        reason = DitRowSplitReason::kFewSamples;
        size_t len = std::strlen(std::strcpy(e.detail, "样本"));
        for (int i = 0; i < nth; ++i) {
            std::snprintf(e.detail + len, sizeof e.detail - len, "%s%d", i == 0 ? " " : ",", e.slot[i].n_samples);
            len = std::strlen(e.detail);
        }
    } else if (!dit_row_split_bounds(e.m, cost, nth, bounds)) {
        reason = DitRowSplitReason::kInvalidBounds;
    } else {
        for (int i = 0; i < nth; ++i) {
            const int64_t even_rows = static_cast<int64_t>(e.m) * (i + 1) / nth - static_cast<int64_t>(e.m) * i / nth;
            const int64_t current_rows = first ? even_rows : e.bounds[i + 1] - e.bounds[i];
            even_wall = std::max(even_wall, even_rows * cost[i]);
            current_wall = std::max(current_wall, static_cast<double>(current_rows) * cost[i]);
            new_wall = std::max(new_wall, static_cast<double>(bounds[i + 1] - bounds[i]) * cost[i]);
        }
        e.gain = current_wall > 0.0 ? 1.0 - new_wall / current_wall : 0.0;
        better = new_wall <= current_wall * (1.0 - kMinGain);
        if (first && !better) {
            reason = DitRowSplitReason::kGainBelowThreshold;
            std::snprintf(e.detail, sizeof e.detail, "预计收益 %.2f%%", e.gain * 100.0);
        }
    }
    for (int i = 0; i < nth; ++i) e.cpu_mask[i] = e.slot[i].cpu_mask;
    if (reason != DitRowSplitReason::kNone) {
        e.reason = reason;
        e.window_calls[first ? 0 : 1] = window;
        e.state.store(kEven, std::memory_order_release);
        return;
    }
    for (int i = 0; i < nth; ++i) e.ns_per_row[i] = cost[i];
    // 用同一窗的行耗时比较均分与实际发布的边界。
    e.even_wall_us = even_wall / 1000.0;
    e.weighted_wall_us = (better ? new_wall : current_wall) / 1000.0;
    e.gain = 1.0 - e.weighted_wall_us / e.even_wall_us;
    // 第二窗复测未再快 2% 时保留第一窗的临时边界。
    if (better) publish_bounds(e, bounds, nth);
    e.reason = DitRowSplitReason::kNone;
    e.window_calls[first ? 0 : 1] = window;
    if (first) {
        clear_window(e);
        e.state.store(kMeasuringWeighted, std::memory_order_release);
    } else {
        e.state.store(kWeighted, std::memory_order_release);
    }
}

DitRowSplitLease acquire_impl(int k, int64_t n, int ith, int nth, bool reuse = false) {
    DitRowSplitLease lease;
    lease.n = n;
    lease.ith = ith;
    // 均分是默认与回退路径，和原实现逐位相同。
    lease.begin = nth > 0 ? n * ith / nth : 0;
    lease.end = nth > 0 ? n * (ith + 1) / nth : 0;
    if (g_split.mode != DitRowSplitMode::kAuto || !g_split.pin_requested) return lease;
    // 线程数不在 2～kMaxThreads 时，同一次调用的所有线程都在这里返回均分，不读写测量状态。
    if (ith < 0 || ith >= kMaxThreads || nth <= 1 || nth > kMaxThreads) return lease;
    DitRowSplitEntry* e = find_entry(k, n);
    if (e == nullptr) return lease;
    const int32_t state = e->state.load(std::memory_order_acquire);
    if (state == kEven || (reuse && state != kWeighted)) return lease;
    // 线程数在首次测量时记下，此后不一致则均分；同次调用各线程写入的是同一个值。
    int32_t seen = e->nth.load(std::memory_order_relaxed);
    if (seen == 0) {
        e->nth.store(nth, std::memory_order_relaxed);
        seen = nth;
    }
    if (seen != nth) return lease;
    if (state != kMeasuringEven) {  // 临时或最终边界已发布
        const uint64_t packed = e->range[ith].load(std::memory_order_relaxed);
        lease.begin = static_cast<int64_t>(packed >> 32);
        lease.end = static_cast<int64_t>(packed & 0xffffffffu);
        if (state == kWeighted) return lease;  // 已定稿：之后不再计时
    }
    // 以下为两个测量窗共用的路径：记录入口 CPU 与计时起点。
    const int cpu = current_cpu();
    e->slot[ith].cpu_mask |= cpu >= 0 && cpu <= kMaxCpu ? (uint64_t{1} << cpu) : kDitRowSplitCpuUnknown;
    lease.entry = e;
    lease.t0 = now_ns();
    if (e->window_start.load(std::memory_order_relaxed) == 0)
        e->window_start.store(lease.t0, std::memory_order_relaxed);
    return lease;
}

// 掩码对应的 CPU 列表，多个以 | 连接；含未知位或为空时给出文字说明。
std::string cpu_list(uint64_t mask) {
    if ((mask & kDitRowSplitCpuUnknown) != 0) return "未知";
    std::string out;
    char item[8];
    int count = 0;
    for (int cpu = 0; cpu <= kMaxCpu; ++cpu) {
        if ((mask & (uint64_t{1} << cpu)) == 0) continue;
        std::snprintf(item, sizeof item, "%s%d", count == 0 ? "" : "|", cpu);
        out += item;
        ++count;
    }
    return count > 0 ? out : std::string("?");
}

// cpu=5,6,7 形式的线程→CPU 映射。
std::string describe_cpu(const uint64_t* masks, int nth) {
    std::string out;
    for (int i = 0; i < nth; ++i) out += (i == 0 ? "" : ",") + cpu_list(masks[i]);
    return out;
}

std::string join_bounds(const int64_t* values, int count) {
    std::string out;
    char item[24];
    for (int i = 0; i <= count; ++i) {
        std::snprintf(item, sizeof item, "%s%" PRId64, i == 0 ? "" : ",", values[i]);
        out += item;
    }
    return out;
}

std::string join_costs(const double* values, int count) {
    std::string out;
    char item[24];
    for (int i = 0; i < count; ++i) {
        std::snprintf(item, sizeof item, "%s%.1f", i == 0 ? "" : ",", values[i]);
        out += item;
    }
    return out;
}

}  // namespace

bool dit_row_split_parse(const char* text, DitRowSplitMode* mode) {
    if (mode == nullptr) return false;
    if (text == nullptr || *text == '\0') {
        *mode = dit_row_split_platform_default();
        return true;
    }
    if (std::strcmp(text, "off") == 0)
        *mode = DitRowSplitMode::kOff;
    else if (std::strcmp(text, "even") == 0)
        *mode = DitRowSplitMode::kEven;
    else if (std::strcmp(text, "auto") == 0)
        *mode = DitRowSplitMode::kAuto;
    else {
        *mode = DitRowSplitMode::kOff;
        return false;
    }
    return true;
}

DitRowSplitMode dit_row_split_env() {
    DitRowSplitMode mode = DitRowSplitMode::kOff;
    dit_row_split_parse(std::getenv("VOXCPM_DIT_ROW_SPLIT"), &mode);
    return mode;
}

DitRowSplitMode dit_row_split_platform_default() {
#if defined(__ANDROID__)
    return DitRowSplitMode::kOff;  // SM6650 尚未复验，显式设 auto 后才启用
#else
    return DitRowSplitMode::kAuto;
#endif
}

const char* dit_row_split_mode_name(DitRowSplitMode mode) {
    switch (mode) {
        case DitRowSplitMode::kOff:
            return "off";
        case DitRowSplitMode::kEven:
            return "even";
        default:
            return "auto";
    }
}

void dit_row_split_register(int k, int m) {
    if (k <= 0 || m <= 0 || find_entry(k, m) != nullptr) return;
    if (g_split.n_entries >= kMaxShapes) {
        std::fprintf(stderr, "[dit-split] k=%d m=%d 超出形状上限 %d，均分\n", k, m, kMaxShapes);
        return;
    }
    DitRowSplitEntry& e = g_split.entries[g_split.n_entries++];
    e.k = k;
    e.m = m;
    reset_entry(e);
}

void dit_row_split_configure(DitRowSplitMode mode, bool pin_requested) {
    g_split.mode = mode;
    g_split.pin_requested = pin_requested;
    for (int i = 0; i < g_split.n_entries; ++i) reset_entry(g_split.entries[i]);
}

bool dit_row_split_bounds(int64_t n, const double* ns_per_row, int nth, int64_t* bounds) {
    if (ns_per_row == nullptr || bounds == nullptr || nth <= 1 || nth > kMaxThreads || n < nth) return false;
    double rate[kMaxThreads] = {};
    double max_rate = 0.0;
    for (int i = 0; i < nth; ++i) {
        if (!(ns_per_row[i] > 0.0) || !std::isfinite(ns_per_row[i])) return false;
        rate[i] = 1.0 / ns_per_row[i];  // 行吞吐
        if (!std::isfinite(rate[i])) return false;
        max_rate = std::max(max_rate, rate[i]);
    }
    double min_rate = 1.0;
    for (int i = 0; i < nth; ++i) {
        rate[i] /= max_rate;  // 以最大吞吐为 1，极端快慢组合下不溢出
        min_rate = std::min(min_rate, rate[i]);
    }
    if (min_rate <= 0.0) min_rate = std::numeric_limits<double>::min();  // 下溢为 0 的线程恒触下限
    // 份额夹在 [0.5, 2.0]/nth：实测严重失真时，加权分配的损失有界。有界归一化的解为
    // share_i = clamp(c × rate_i, lo, hi)，c 使份额之和为 1。左侧随 c 单调不减且连续，取值
    // 从全部触下限（0.5）到全部触上限（2），对 c 几何二分即得唯一解：区间内的线程与吞吐
    // 成正比，区间外的取边界，份额之和为 1 后再累加取整。
    const double lo = kShareLo / nth;
    const double hi = kShareHi / nth;
    const auto clamp_sum = [&](double c) {
        double total = 0.0;
        for (int i = 0; i < nth; ++i) total += std::clamp(c * rate[i], lo, hi);
        return total;
    };
    double low = lo;              // 所有线程触下限
    double high = hi / min_rate;  // 所有线程触上限
    if (!(clamp_sum(low) <= 1.0 && clamp_sum(high) >= 1.0)) return false;
    for (int iter = 0; iter < 200; ++iter) {
        const double mid = std::exp(0.5 * (std::log(low) + std::log(high)));
        if (!(mid > low && mid < high)) break;
        if (clamp_sum(mid) < 1.0)
            low = mid;
        else
            high = mid;
    }
    const double c = std::exp(0.5 * (std::log(low) + std::log(high)));
    double share[kMaxThreads] = {};
    double total = 0.0;
    for (int i = 0; i < nth; ++i) {
        share[i] = std::clamp(c * rate[i], lo, hi);
        total += share[i];
    }
    if (!(std::fabs(total - 1.0) < 1e-9)) return false;
    int64_t previous = 0;
    double accumulated = 0.0;
    bounds[0] = 0;
    for (int i = 0; i < nth - 1; ++i) {
        accumulated += static_cast<double>(n) * share[i];
        const int64_t lower = previous + 1;       // 每个线程至少 1 行
        const int64_t upper = n - (nth - 1 - i);  // 给后续线程各留 1 行
        bounds[i + 1] = std::clamp(static_cast<int64_t>(std::llround(accumulated)), lower, upper);
        previous = bounds[i + 1];
    }
    bounds[nth] = n;
    return true;
}

DitRowSplitLease dit_row_split_reuse(int k, int64_t n, int ith, int nth) {
    return acquire_impl(k, n, ith, nth, true);
}

DitRowSplitLease dit_row_split_acquire(int k, int64_t n, int ith, int nth) {
    return acquire_impl(k, n, ith, nth);
}

void dit_row_split_release(const DitRowSplitLease& lease) {
    DitRowSplitEntry* e = lease.entry;
    if (e == nullptr) return;
    ThreadSlot& slot = e->slot[lease.ith];
    const int64_t rows = lease.end - lease.begin;
    const uint64_t t1 = now_ns();
    if (lease.t0 == 0 || t1 < lease.t0) slot.clock_error = true;
    const uint64_t ns = slot.clock_error ? 0 : t1 - lease.t0;
    if (rows > 0 && ns > 0 && slot.n_samples < kMaxWindowCalls)
        slot.ns_per_row[slot.n_samples++] = static_cast<double>(ns) / static_cast<double>(rows);
    const int nth = e->nth.load(std::memory_order_relaxed);
    const uint32_t done = e->calls.fetch_add(1, std::memory_order_acq_rel) + 1;
    // 只在调用边界（已完成的线程-调用数是 nth 的整数倍）判定窗是否结束。
    if (nth <= 0 || done % static_cast<uint32_t>(nth) != 0) return;
    const uint32_t calls = done / static_cast<uint32_t>(nth);
    const uint64_t start = e->window_start.load(std::memory_order_relaxed);
    if (calls >= static_cast<uint32_t>(kMinWindowCalls) &&
        (calls >= static_cast<uint32_t>(kMaxWindowCalls) ||
         (start != 0 && t1 >= start && t1 - start >= kMinWindowSpanNs)))
        finalize(*e);
}

bool dit_row_split_status(int k, int m, DitRowSplitStatus* status) {
    DitRowSplitEntry* e = find_entry(k, m);
    if (e == nullptr || status == nullptr) return false;
    DitRowSplitStatus s;
    const int32_t state = e->state.load(std::memory_order_acquire);
    const int nth = e->nth.load(std::memory_order_relaxed);
    s.state = static_cast<DitRowSplitState>(state);
    s.nth = nth;
    s.reason = e->reason;
    s.gain = e->gain;
    s.window_calls[0] = e->window_calls[0];
    s.window_calls[1] = e->window_calls[1];
    s.detail = e->detail;
    s.even_wall_us = e->even_wall_us;
    s.weighted_wall_us = e->weighted_wall_us;
    if (state == kMeasuringEven || state == kMeasuringWeighted) {
        // 测量中：槽位仍在被工作线程写入，只能在图空闲时读取。当前窗尚未采到样本时
        // （例如刚进入第二窗），映射仍展示最近一个已完成窗的观测结果。
        bool sampled = false;
        for (int i = 0; i < nth && i < kMaxThreads; ++i) sampled = sampled || e->slot[i].cpu_mask != 0;
        for (int i = 0; i < kMaxThreads; ++i)
            s.cpu_mask[i] = sampled || i >= nth ? e->slot[i].cpu_mask : e->cpu_mask[i];
        for (int i = 0; i < nth && i < kMaxThreads; ++i) s.samples = std::max(s.samples, e->slot[i].n_samples);
    } else {
        s.samples = e->window_calls[1] > 0 ? e->window_calls[1] : e->window_calls[0];
        for (int i = 0; i < kMaxThreads; ++i) s.cpu_mask[i] = e->cpu_mask[i];
    }
    // 边界只在临时加权与加权状态下有效，且线程数必须合法。
    if ((state == kMeasuringWeighted || state == kWeighted) && nth > 1 && nth <= kMaxThreads) {
        for (int i = 0; i <= nth; ++i) s.bounds[i] = e->bounds[i];
        for (int i = 0; i < nth; ++i) s.ns_per_row[i] = e->ns_per_row[i];
    }
    *status = s;
    return true;
}

std::string dit_row_split_report() {
    char line[96];
    std::snprintf(line, sizeof line, "mode=%s pin_requested=%d shapes=%d\n", dit_row_split_mode_name(g_split.mode),
                  g_split.pin_requested ? 1 : 0, g_split.n_entries);
    std::string out = line;
    for (int i = 0; i < g_split.n_entries; ++i)
        out += dit_row_split_describe(g_split.entries[i].k, g_split.entries[i].m) + "\n";
    return out;
}

std::string dit_row_split_describe(int k, int m) {
    DitRowSplitStatus s;
    if (!dit_row_split_status(k, m, &s)) return "k=" + std::to_string(k) + " m=" + std::to_string(m) + " 未登记，均分";
    std::string out = "k=" + std::to_string(k) + " m=" + std::to_string(m) +
                      " nth=" + (s.nth > 0 ? std::to_string(s.nth) : std::string("未定"));
    const std::string detail = s.detail.empty() ? std::string() : "：" + s.detail;
    char line[160];
    switch (s.state) {
        case DitRowSplitState::kEven: {
            std::string why = "按配置均分";
            if (s.reason == DitRowSplitReason::kByConfig)
                why = g_split.mode == DitRowSplitMode::kAuto
                          ? "未请求绑核"
                          : std::string("模式 ") + dit_row_split_mode_name(g_split.mode);
            else if (s.reason == DitRowSplitReason::kCpuUnstable)
                why = "测量窗内线程映射不稳定";
            else if (s.reason == DitRowSplitReason::kFewSamples)
                why = "有效样本不足";
            else if (s.reason == DitRowSplitReason::kClockError)
                why = "测量时钟异常";
            else if (s.reason == DitRowSplitReason::kInvalidBounds)
                why = "分区计算失败";
            else if (s.reason == DitRowSplitReason::kFewRows)
                why = "行数少于线程数";
            else if (s.reason == DitRowSplitReason::kGainBelowThreshold)
                why = "预计收益不足 2%";
            out += " 均分（" + why + detail + "）";
            break;
        }
        case DitRowSplitState::kMeasuringEven:
            if (s.samples == 0) {
                out += " 均分（等待首个测量窗）";
            } else {
                std::snprintf(line, sizeof line, " 均分（第一窗测量中，样本 %d）", s.samples);
                out += line;
            }
            break;
        case DitRowSplitState::kMeasuringWeighted:
            std::snprintf(line, sizeof line, " 临时加权（第二窗测量中，样本 %d） bounds=", s.samples);
            out += line;
            break;
        case DitRowSplitState::kWeighted:
            out += " 加权 bounds=";
            break;
    }
    if (s.state == DitRowSplitState::kMeasuringWeighted || s.state == DitRowSplitState::kWeighted)
        out += join_bounds(s.bounds, s.nth) + " ns_per_row=" + join_costs(s.ns_per_row, s.nth);
    if (s.state == DitRowSplitState::kWeighted) {
        std::snprintf(line, sizeof line, " wall_us even=%.1f weighted=%.1f samples=%d+%d", s.even_wall_us,
                      s.weighted_wall_us, s.window_calls[0], s.window_calls[1]);
        out += line;
    }
    // 线程→CPU 映射只来自测量窗内的采样；未测量（如强制边界）时不展示。
    bool measured = false;
    for (int i = 0; i < s.nth && i < kMaxThreads; ++i) measured = measured || s.cpu_mask[i] != 0;
    if (measured) out += " cpu=" + describe_cpu(s.cpu_mask, s.nth);
    return out;
}

bool dit_row_split_any_registered() {
    return g_split.n_entries > 0;
}

void dit_row_split_reset_for_test() {
    g_split.n_entries = 0;
}

bool dit_row_split_force_for_test(int k, int m, int nth, const int64_t* bounds) {
    DitRowSplitEntry* e = find_entry(k, m);
    if (e == nullptr || bounds == nullptr || nth <= 1 || nth > kMaxThreads || bounds[0] != 0 || bounds[nth] != m)
        return false;
    for (int i = 0; i < nth; ++i)
        if (bounds[i + 1] <= bounds[i]) return false;
    publish_bounds(*e, bounds, nth);
    e->nth.store(nth, std::memory_order_release);
    e->reason = DitRowSplitReason::kNone;
    e->gain = 0.0;
    e->detail[0] = '\0';
    e->window_calls[0] = e->window_calls[1] = 0;
    std::fill(e->cpu_mask, e->cpu_mask + kMaxThreads, uint64_t{0});
    e->state.store(kWeighted, std::memory_order_release);
    return true;
}

void dit_row_split_set_probe_for_test(const DitRowSplitProbe* probe) {
    g_probe = probe != nullptr ? *probe : DitRowSplitProbe{};
}

}  // namespace voxcpm
