/**
 * @file dit-matmul-split.h
 * @brief DiT 五列内核的输出行分配
 *
 * 内核按输出行切给各线程。线程号与物理核一一绑定（ggml 线程池 strict_cpu）时，
 * 大小核的行吞吐不同，均分让快核先结束、在屏障空等。本模块对每种形状先用
 * 第一窗（均分下至少 8 次调用且跨越 10 ms）测各线程的 ns/row，按吞吐占比发布
 * 临时边界；再用同样长度的第二窗在临时边界下复测定稿，之后不再计时。
 * 每行是独立点积，归约顺序与执行线程无关，输出逐位不变。
 *
 * 保持均分的情形：VOXCPM_DIT_ROW_SPLIT=off/even、未请求绑核、线程数不在 2～8 或与
 * 测量时不同、样本不足、测量窗内线程迁移或共用同一 CPU、预计收益不足 2%。
 * 线程数不在 2～8 时，同一次调用的所有线程按同一规则均分，且不读写测量状态。
 *
 * 并发约定：同一次调用内所有线程在节点屏障前完成 acquire→compute→release；
 * 最后一个 release（窗尾）在到达屏障前发布新边界。其余线程只能在下一节点、
 * 即屏障之后读到新边界，因此一次调用内各行区间不重叠且完整覆盖。
 *
 * 日志语义：configure 的 pin_requested 只是请求（ggml 线程池 strict_cpu 加进程亲和
 * 掩码），不代表操作系统已绑核成功。线程→CPU 的实际映射只来自测量窗内每次内核
 * 入口处的 sched_getcpu() 采样，见 DitRowSplitStatus::cpu_mask；未测量时为 0。
 */

#pragma once

#include <cstdint>
#include <string>

namespace voxcpm {

// 参与加权的线程数上限；超过后均分。
constexpr int kDitRowSplitMaxThreads = 8;
// cpu_mask 中表示“CPU 编号未知”的位；其余第 i 位对应 CPU i（0～62）。
constexpr uint64_t kDitRowSplitCpuUnknown = 1ull << 63;

enum class DitRowSplitMode { kOff, kEven, kAuto };

// 条目的运行期状态。auto 且已请求绑核时依次经过 均分测量 → 临时加权 → 加权，
// 任一窗判定保持均分后停在 kEven。
enum class DitRowSplitState : int32_t {
    kEven = 0,               // 均分，不测量
    kMeasuringEven = 1,      // 均分，第一窗测量中
    kWeighted = 2,           // 加权，已定稿
    kMeasuringWeighted = 3,  // 临时加权，第二窗测量中
};

// 保持均分的原因。kNone 表示当前不是均分，或测量窗尚未判定。
enum class DitRowSplitReason : int32_t {
    kNone = 0,     // 当前不是均分
    kByConfig,     // 模式为 off/even，或未请求绑核
    kCpuUnstable,  // 测量窗内有线程迁移、CPU 编号未知，或两个线程号落在同一 CPU
    kFewSamples,   // 有效样本不足
    kClockError,
    kInvalidBounds,
    kFewRows,             // 行数少于线程数
    kGainBelowThreshold,  // 预计收益不足 2%
};

// 某个形状的分配结果，图空闲时读取。
struct DitRowSplitStatus {
    DitRowSplitState state = DitRowSplitState::kEven;
    DitRowSplitReason reason = DitRowSplitReason::kNone;
    int nth = 0;                   // 测量时记下的线程数；0 表示尚未进入测量
    int samples = 0;               // 当前（或最近一）窗内每个线程的采样数
    int window_calls[2] = {0, 0};  // 两个测量窗各自的采样数
    // 仅 state 为 kMeasuringWeighted / kWeighted 时有效。
    int64_t bounds[kDitRowSplitMaxThreads + 1] = {};
    double ns_per_row[kDitRowSplitMaxThreads] = {};
    double gain = 0.0;              // 最近一窗按实测耗时预计的完成时间降幅
    double even_wall_us = 0.0;      // 按本窗行耗时估算的均分完成时间
    double weighted_wall_us = 0.0;  // 按本窗行耗时估算的已发布边界完成时间
    // 最近一窗各线程入口处观测到的 CPU 位图，未测量为 0。
    uint64_t cpu_mask[kDitRowSplitMaxThreads] = {};
    std::string detail;  // 保持均分时的具体说明
};

// 解析 VOXCPM_DIT_ROW_SPLIT 取值 off | even | auto。空指针或空串取平台默认值：
// Linux 为 auto，Android 为 off（SM6650 尚未复验）。非法取值返回 false 并置为 kOff。
bool dit_row_split_parse(const char* text, DitRowSplitMode* mode);
DitRowSplitMode dit_row_split_env();  // 非法取值按 off
DitRowSplitMode dit_row_split_platform_default();
const char* dit_row_split_mode_name(DitRowSplitMode mode);

// 图构建期登记形状（单线程）。未登记的形状在内核里保持均分。
void dit_row_split_register(int k, int m);

// 图运行前调用：pin_requested 表示已请求 ggml 线程号与物理核一一对应。已有登记全部
// 复位，kAuto 且 pin_requested 时从测量窗重新开始，其余情形直接均分。
void dit_row_split_configure(DitRowSplitMode mode, bool pin_requested);

// 纯函数：各线程单位行耗时（ns/row，有限正数）→ 连续行边界 bounds[0..nth]。
// 份额与 1/ns_per_row 成正比并夹在 [0.5, 2.0]/nth，夹取后重新归一，份额之和为 1，
// 再累加取整（各线程行数与份额相差不超过 1 行）。bounds[0]=0、bounds[nth]=n、严格
// 递增。输入无效返回 false。
bool dit_row_split_bounds(int64_t n, const double* ns_per_row, int nth, int64_t* bounds);

// ---- 以下两个仅供 dit_mul_mat 的 custom op task 调用 ----
struct DitRowSplitEntry;

// acquire 始终返回线程 ith 的 [begin, end)；entry 非空表示本次调用参与测量，
// 计算结束后必须调用 release。热路径内不加锁、不打印、不分配内存。
struct DitRowSplitLease {
    DitRowSplitEntry* entry = nullptr;
    int64_t begin = 0;
    int64_t end = 0;
    int64_t n = 0;
    int ith = 0;
    uint64_t t0 = 0;
};
DitRowSplitLease dit_row_split_acquire(int k, int64_t n, int ith, int nth);
void dit_row_split_release(const DitRowSplitLease& lease);

// 诊断：各形状的分配结果与保持均分的原因，每条一行。图空闲时调用。
std::string dit_row_split_report();
// 单个形状的分配结果，同 report 的一行。
std::string dit_row_split_describe(int k, int m);
bool dit_row_split_any_registered();
// 单个形状的当前状态；未登记返回 false。
bool dit_row_split_status(int k, int m, DitRowSplitStatus* status);

// ---- 测试钩子（均须在图空闲时调用）----
// 清空登记表。
void dit_row_split_reset_for_test();
// 直接发布边界并标记为已定稿的加权；边界非法或形状未登记返回 false。
bool dit_row_split_force_for_test(int k, int m, int nth, const int64_t* bounds);
// 注入时钟与 CPU 采样，使状态机可确定性地复现；now_ns 为空时用真实时钟。
// lease 在每次 acquire 返回前被调用（包括不参与测量的调用），measuring 表示该次
// 调用是否计入测量窗。传入空指针恢复默认。
struct DitRowSplitProbe {
    uint64_t (*now_ns)(void* ctx) = nullptr;
    int (*cpu)(void* ctx) = nullptr;
    void (*lease)(void* ctx, int ith, int nth, int64_t begin, int64_t end, int measuring) = nullptr;
    void* ctx = nullptr;
};
void dit_row_split_set_probe_for_test(const DitRowSplitProbe* probe);

}  // namespace voxcpm
