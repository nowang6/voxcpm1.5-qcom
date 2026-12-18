/**
 * @file dit_row_split_test.cpp
 * @brief DiT 五列内核输出行分配的单元测试，不依赖 ggml 与 FMLAL 内核，主机和端侧都运行
 *
 * 1. 边界纯函数：连续全覆盖、每线程至少一行、份额在 [0.5, 2.0]/nth 内（允许一行舍入）。
 * 2. 开关解析与平台默认值。
 * 3. 用注入的时钟和 CPU 采样模拟多线程协议：每次模拟调用按 acquire → 推进时钟
 *    （行数 × 该线程 ns/row）→ release 逐线程执行，状态机的每一步转移都由测试决定，
 *    结果与运行机器无关。覆盖线程数超过上限、线程数切换、auto 两窗全流程、
 *    各类回退原因与强制边界。
 *
 * 退出码 0 为通过；非 0 为第一个失败断言的行号（900～901、9000+ 为框架错误）。
 */

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "../src/dit-matmul-split.h"

using namespace voxcpm;
using Mode = DitRowSplitMode;
using State = DitRowSplitState;
using Reason = DitRowSplitReason;

namespace {

constexpr int kMax = kDitRowSplitMaxThreads;
constexpr int kK = 1024;
constexpr auto kNpos = std::string::npos;
int g_checks = 0;

// 失败时打印断言并返回行号，供定位。
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return __LINE__;                                                     \
        }                                                                        \
    } while (0)

int64_t even_end(int64_t n, int ith, int nth) {
    return n * (ith + 1) / nth;
}

// 验收：bounds[0]=0、bounds[nth]=n、严格递增（每线程至少一行、连续全覆盖），
// 各线程行数在 [0.5, 2.0]×n/nth 内允许一行舍入误差。
int check_bounds(const int64_t* b, int nth, int64_t n) {
    CHECK(b[0] == 0);
    CHECK(b[nth] == n);
    for (int i = 0; i < nth; ++i) {
        const int64_t rows = b[i + 1] - b[i];
        CHECK(rows >= 1);
        CHECK(static_cast<double>(rows) >= 0.5 * static_cast<double>(n) / nth - 1.0);
        CHECK(static_cast<double>(rows) <= 2.0 * static_cast<double>(n) / nth + 1.0);
    }
    return 0;
}

int test_bounds() {
    int64_t b[kMax + 2] = {};
    // 1) 相同耗时 → 均分（允许 ±1 行）。
    for (int nth = 2; nth <= kMax; ++nth) {
        for (const int64_t n : {128, 1024, 4096}) {
            const std::vector<double> cost(nth, 250.0);
            CHECK(dit_row_split_bounds(n, cost.data(), nth, b));
            if (const int rc = check_bounds(b, nth, n)) return rc;
            for (int i = 0; i < nth; ++i) CHECK(std::llabs((b[i + 1] - b[i]) - n / nth) <= 1);
        }
    }
    // 2) 未触发夹取：行数与 n × 吞吐占比相差不超过 1 行，快核行数更多；慢核位置轮换。
    {
        const int64_t n = 1024;
        const double base[3] = {247.5, 247.6, 143.9};
        for (int rotate = 0; rotate < 3; ++rotate) {
            double cost[3];
            for (int i = 0; i < 3; ++i) cost[i] = base[(i + rotate) % 3];
            CHECK(dit_row_split_bounds(n, cost, 3, b));
            if (const int rc = check_bounds(b, 3, n)) return rc;
            double rate[3], sum = 0.0;
            for (int i = 0; i < 3; ++i) {
                rate[i] = 1.0 / cost[i];
                sum += rate[i];
            }
            double acc = 0.0;
            for (int i = 0; i < 2; ++i) {
                acc += static_cast<double>(n) * rate[i] / sum;
                CHECK(std::llabs(b[i + 1] - static_cast<int64_t>(std::llround(acc))) <= 1);
            }
            const int fast = static_cast<int>(std::find(cost, cost + 3, 143.9) - cost);
            CHECK(b[fast + 1] - b[fast] > b[(fast + 1) % 3 + 1] - b[(fast + 1) % 3]);
        }
    }
    // 3) 最慢/最快线程位置轮换，2～8 线程，128/1024/4096 行：极端线程被夹到边界，其余线程均分剩余行。
    for (int nth = 2; nth <= kMax; ++nth) {
        for (int pos = 0; pos < nth; ++pos) {
            for (const bool slow : {true, false}) {
                for (const int64_t n : {128, 1024, 4096}) {
                    std::vector<double> cost(nth, 100.0);
                    cost[pos] = slow ? 1e9 : 1e-9;
                    CHECK(dit_row_split_bounds(n, cost.data(), nth, b));
                    if (const int rc = check_bounds(b, nth, n)) return rc;
                    // 极端线程被夹到边界：慢线程 0.5/nth；快线程 2/nth，2 线程时受另一线程下限约束。
                    const double extreme = slow ? 0.5 / nth : std::min(2.0 / nth, 1.0 - 0.5 * (nth - 1) / nth);
                    CHECK(std::fabs(static_cast<double>(b[pos + 1] - b[pos]) - extreme * static_cast<double>(n)) <=
                          1.0);
                    const double rest = (1.0 - extreme) / (nth - 1) * static_cast<double>(n);
                    for (int i = 0; i < nth; ++i)
                        if (i != pos) CHECK(std::fabs(static_cast<double>(b[i + 1] - b[i]) - rest) <= 1.0);
                }
            }
        }
        // 交替、等比、倒序等比、混合极端：行数从 n == nth 起验证。
        std::vector<std::vector<double>> patterns;
        {
            std::vector<double> alternating(nth), geometric(nth), reversed(nth), mixed(nth);
            for (int i = 0; i < nth; ++i) {
                alternating[i] = i % 2 == 0 ? 100.0 : 1e6;
                geometric[i] = 100.0 * std::pow(10.0, i);
                reversed[i] = 100.0 * std::pow(10.0, nth - 1 - i);
                mixed[i] = i % 2 == 0 ? 1e-9 : 1e9;
            }
            patterns = {alternating, geometric, reversed, mixed};
        }
        for (const std::vector<double>& cost : patterns) {
            for (const int64_t n : {nth, 128, 1024, 4096}) {
                CHECK(dit_row_split_bounds(n, cost.data(), nth, b));
                if (const int rc = check_bounds(b, nth, n)) return rc;
            }
        }
    }
    // 4) 评审用例：n=4096、3 线程、[1, 1, 1000]，末线程不低于理论下限 682.67 减一行。
    {
        const double cost[3] = {1.0, 1.0, 1000.0};
        CHECK(dit_row_split_bounds(4096, cost, 3, b));
        if (const int rc = check_bounds(b, 3, 4096)) return rc;
        CHECK(b[3] - b[2] >= 682);
        CHECK(b[3] - b[2] <= 684);
    }
    // 5) 非法输入：线程数越界、行数不足、非正或非有限耗时、空指针。
    {
        const double cost[3] = {100.0, 100.0, 100.0};
        const double zero[3] = {100.0, 0.0, 100.0};
        const double neg[3] = {100.0, -1.0, 100.0};
        const double nan[3] = {100.0, std::nan(""), 100.0};
        const double inf[3] = {100.0, std::numeric_limits<double>::infinity(), 100.0};
        const double denormal[2] = {1e-320, 1e-320};
        const double nine[9] = {100, 100, 100, 100, 100, 100, 100, 100, 100};
        CHECK(!dit_row_split_bounds(2, cost, 3, b));
        CHECK(!dit_row_split_bounds(1024, cost, 1, b) && !dit_row_split_bounds(1024, nine, 9, b));
        CHECK(!dit_row_split_bounds(1024, zero, 3, b) && !dit_row_split_bounds(1024, neg, 3, b));
        CHECK(!dit_row_split_bounds(1024, nan, 3, b) && !dit_row_split_bounds(1024, inf, 3, b));
        CHECK(!dit_row_split_bounds(1024, denormal, 2, b));
        CHECK(!dit_row_split_bounds(1024, nullptr, 3, b) && !dit_row_split_bounds(1024, cost, 3, nullptr));
        CHECK(!dit_row_split_bounds(1024, cost, 0, b) && !dit_row_split_bounds(1024, cost, -1, b));
    }
    return 0;
}

int test_parse() {
    // 合法值：返回成功且枚举匹配。
    DitRowSplitMode mode = Mode::kAuto;
    CHECK(dit_row_split_parse("off", &mode));
    CHECK(mode == Mode::kOff);
    CHECK(dit_row_split_parse("even", &mode));
    CHECK(mode == Mode::kEven);
    CHECK(dit_row_split_parse("auto", &mode));
    CHECK(mode == Mode::kAuto);
    // 非法值：返回失败并回退 off。
    mode = Mode::kAuto;
    CHECK(!dit_row_split_parse("bogus", &mode));
    CHECK(mode == Mode::kOff);
    CHECK(!dit_row_split_parse("AUTO", &mode) && mode == Mode::kOff);
    CHECK(!dit_row_split_parse(" auto", &mode) && mode == Mode::kOff);
    // 空串与空指针：返回成功并取平台默认值。
    const DitRowSplitMode platform = dit_row_split_platform_default();
#if defined(__ANDROID__)
    CHECK(platform == Mode::kOff);
#else
    CHECK(platform == Mode::kAuto);
#endif
    mode = Mode::kEven;
    CHECK(dit_row_split_parse("", &mode));
    CHECK(mode == platform);
    CHECK(dit_row_split_parse(nullptr, &mode));
    CHECK(mode == platform);
    CHECK(!dit_row_split_parse("auto", nullptr));
    CHECK(std::strcmp(dit_row_split_mode_name(Mode::kOff), "off") == 0);
    CHECK(std::strcmp(dit_row_split_mode_name(Mode::kEven), "even") == 0);
    CHECK(std::strcmp(dit_row_split_mode_name(Mode::kAuto), "auto") == 0);
    // 环境变量：未设置取平台默认值，非法值按 off。
    unsetenv("VOXCPM_DIT_ROW_SPLIT");
    CHECK(dit_row_split_env() == platform);
    for (const char* text : {"off", "even", "auto"}) {
        setenv("VOXCPM_DIT_ROW_SPLIT", text, 1);
        DitRowSplitMode expected = Mode::kOff;
        CHECK(dit_row_split_parse(text, &expected));
        CHECK(dit_row_split_env() == expected);
    }
    setenv("VOXCPM_DIT_ROW_SPLIT", "bogus", 1);
    CHECK(dit_row_split_env() == Mode::kOff);
    setenv("VOXCPM_DIT_ROW_SPLIT", "", 1);
    CHECK(dit_row_split_env() == platform);
    unsetenv("VOXCPM_DIT_ROW_SPLIT");
    return 0;
}

// ---- 多线程协议模拟 ----

constexpr int kMigrate = -2;  // CPU 取值：随调用在两个 CPU 间切换

struct Fake {
    uint64_t now = 1000000;  // 模拟单调时钟（ns）
    int call = 0;            // 已完成的模拟调用数
    int ith = 0;             // 正在 acquire 的线程号
    std::vector<int> cpu;    // 各线程入口 CPU
    uint64_t gap_ns = 0;     // 相邻两次模拟调用之间的间隔
};

uint64_t fake_now(void* ctx) {
    return static_cast<Fake*>(ctx)->now;
}

int fake_cpu(void* ctx) {
    Fake& f = *static_cast<Fake*>(ctx);
    const int value = f.cpu[f.ith];
    return value == kMigrate ? 6 + f.call % 2 : value;
}

struct Call {
    std::vector<int64_t> begin, end;
    std::vector<int> measuring;  // 该线程本次是否计入测量窗
};

// 断言 nth 个区间连续覆盖 [0, n)：expected 非空时逐线程等于 expected，否则等于均分。
// measuring 为 -1 时不检查，0 要求全部不测量，1 要求全部测量。
int check_call(const Call& c, int64_t n, int nth, const std::vector<int64_t>* expected, int measuring) {
    CHECK(static_cast<int>(c.begin.size()) == nth);
    int64_t next = 0;
    for (int i = 0; i < nth; ++i) {
        CHECK(c.begin[i] == next);
        next = expected ? (*expected)[i + 1] : even_end(n, i, nth);
        CHECK(c.end[i] == next);
        if (measuring >= 0) CHECK(c.measuring[i] == measuring);
    }
    CHECK(next == n);
    return 0;
}

bool same(const DitRowSplitStatus& a, const DitRowSplitStatus& b) {
    return a.state == b.state && a.reason == b.reason && a.nth == b.nth && a.samples == b.samples &&
           a.window_calls[0] == b.window_calls[0] && a.window_calls[1] == b.window_calls[1] && a.gain == b.gain &&
           a.even_wall_us == b.even_wall_us && a.weighted_wall_us == b.weighted_wall_us && a.detail == b.detail &&
           std::equal(a.bounds, a.bounds + kMax + 1, b.bounds) &&
           std::equal(a.ns_per_row, a.ns_per_row + kMax, b.ns_per_row) &&
           std::equal(a.cpu_mask, a.cpu_mask + kMax, b.cpu_mask);
}

std::vector<int64_t> bounds_of(const DitRowSplitStatus& s) {
    return {s.bounds, s.bounds + s.nth + 1};
}

std::string join(const std::vector<int64_t>& values) {
    std::string out;
    char item[24];
    for (size_t i = 0; i < values.size(); ++i) {
        std::snprintf(item, sizeof item, "%s%" PRId64, i == 0 ? "" : ",", values[i]);
        out += item;
    }
    return out;
}

std::vector<int64_t> expected_bounds(int64_t n, const double* cost, int nth) {
    std::vector<int64_t> b(nth + 1);
    if (!dit_row_split_bounds(n, cost, nth, b.data())) std::exit(901);
    return b;
}

// 一个已登记形状加可控的时钟与 CPU。setup 后不可复制或移动（探针持有 fake 的地址）。
struct Sim {
    int k = kK;
    int64_t m = 1024;
    Fake fake;

    void setup(int64_t rows) {
        m = rows;
        dit_row_split_reset_for_test();
        dit_row_split_register(k, m);
        dit_row_split_configure(Mode::kAuto, true);
        fake = Fake{};
        fake.cpu = {5, 6, 7};
        DitRowSplitProbe probe;
        probe.now_ns = &fake_now;
        probe.cpu = &fake_cpu;
        probe.ctx = &fake;
        dit_row_split_set_probe_for_test(&probe);
    }

    DitRowSplitStatus status() const {
        DitRowSplitStatus s;
        if (!dit_row_split_status(k, m, &s)) {
            std::fprintf(stderr, "FAIL 形状 k=%d m=%" PRId64 " 未登记\n", k, m);
            std::exit(900);
        }
        return s;
    }

    void set_cpu(int nth, int base) {
        fake.cpu.resize(nth);
        for (int i = 0; i < nth; ++i) fake.cpu[i] = base + i;
    }

    // 模拟一次内核调用：各线程依次 acquire、计算（时钟前进 行数 × ns/row）、release。
    Call call(int nth, const double* cost) {
        Call c;
        if (static_cast<int>(fake.cpu.size()) != nth) {
            std::fprintf(stderr, "FAIL CPU 设置数 %zu 与线程数 %d 不符\n", fake.cpu.size(), nth);
            std::exit(902);
        }
        for (int ith = 0; ith < nth; ++ith) {
            fake.ith = ith;
            const DitRowSplitLease lease = dit_row_split_acquire(k, m, ith, nth);
            fake.now += static_cast<uint64_t>(std::llround(static_cast<double>(lease.end - lease.begin) * cost[ith]));
            c.begin.push_back(lease.begin);
            c.end.push_back(lease.end);
            c.measuring.push_back(lease.entry != nullptr ? 1 : 0);
            dit_row_split_release(lease);
        }
        fake.now += fake.gap_ns;
        ++fake.call;
        return c;
    }

    // 用当前 CPU 设置模拟 count 次调用。
    int run(int nth, int count, const double* cost, const std::vector<int64_t>* expected, int measuring) {
        for (int i = 0; i < count; ++i)
            if (const int rc = check_call(call(nth, cost), m, nth, expected, measuring)) return rc;
        return 0;
    }

    // 以 3 线程反复调用直到状态离开 from，期间全部计入测量；calls 返回本次的调用数。
    int run_until(State from, const double* cost, const std::vector<int64_t>* expected, int& calls) {
        calls = 0;
        for (int guard = 0; status().state == from; ++guard) {
            if (guard >= 400) {
                std::fprintf(stderr, "FAIL 状态未离开 %d\n", static_cast<int>(from));
                return 9000 + static_cast<int>(from);
            }
            if (const int rc = check_call(call(3, cost), m, 3, expected, 1)) return rc;
            ++calls;
        }
        return 0;
    }
};

int test_config() {
    Sim sim;
    sim.setup(1024);
    const double cost[3] = {250.0, 250.0, 150.0};
    sim.set_cpu(3, 5);
    for (const Mode mode : {Mode::kOff, Mode::kEven}) {
        dit_row_split_configure(mode, true);
        DitRowSplitStatus s = sim.status();
        CHECK(s.state == State::kEven && s.reason == Reason::kByConfig && s.nth == 0);
        if (const int rc = sim.run(3, 5, cost, nullptr, 0)) return rc;
        s = sim.status();
        CHECK(s.state == State::kEven && s.reason == Reason::kByConfig && s.nth == 0 && s.samples == 0);
        const std::string line = dit_row_split_describe(kK, 1024);
        CHECK(line.find(" 均分（模式 " + std::string(dit_row_split_mode_name(mode)) + "）") != kNpos);
        CHECK(line.find("bounds=") == kNpos && line.find("cpu=") == kNpos);
    }
    // auto 但未请求绑核：均分、不测量，报告标明未请求绑核。
    dit_row_split_configure(Mode::kAuto, false);
    if (const int rc = sim.run(3, 5, cost, nullptr, 0)) return rc;
    DitRowSplitStatus s = sim.status();
    CHECK(s.state == State::kEven && s.reason == Reason::kByConfig);
    CHECK(dit_row_split_describe(kK, 1024).find("均分（未请求绑核）") != kNpos);
    CHECK(dit_row_split_report().find("mode=auto pin_requested=0") != kNpos);
    // auto 且已请求绑核，但线程数为 1：均分、不测量，等待首个测量窗。
    dit_row_split_configure(Mode::kAuto, true);
    sim.set_cpu(1, 5);
    if (const int rc = sim.run(1, 3, cost, nullptr, 0)) return rc;
    s = sim.status();
    CHECK(s.state == State::kMeasuringEven && s.nth == 0 && s.samples == 0);
    CHECK(dit_row_split_describe(kK, 1024).find("均分（等待首个测量窗）") != kNpos);
    CHECK(dit_row_split_report().find("mode=auto pin_requested=1") != kNpos);
    // 未登记形状：status 返回 false，describe 说明未登记。
    DitRowSplitStatus other;
    CHECK(!dit_row_split_status(kK, 7, &other));
    CHECK(dit_row_split_describe(kK, 7).find("未登记") != kNpos);
    return 0;
}

// 评审 1.1：9、12、16 个逻辑线程下首次调用后立即收尾、连续多轮、线程数切换。
int test_over_limit_threads() {
    Sim sim;
    const double cost3[3] = {250.0, 250.0, 150.0};
    for (const int nth : {9, 12, 16}) {
        sim.setup(1024);
        const std::vector<double> cost(nth, 100.0);
        sim.set_cpu(nth, 20);
        // 首次调用后立即收尾：全部均分、不测量，报告不出现无效边界。
        if (const int rc = sim.run(nth, 1, cost.data(), nullptr, 0)) return rc;
        const DitRowSplitStatus s = sim.status();
        CHECK(s.state == State::kMeasuringEven && s.nth == 0 && s.samples == 0);
        CHECK(s.window_calls[0] == 0 && s.window_calls[1] == 0);
        const std::string report = dit_row_split_report();
        CHECK(report.find("bounds=") == kNpos && report.find("nth=未定") != kNpos);
        // 连续多轮：无遗漏、无重叠，状态与计数不被污染。
        if (const int rc = sim.run(nth, 100, cost.data(), nullptr, 0)) return rc;
        CHECK(same(s, sim.status()));
        // 切到合法线程数后开始测量；超限线程的调用不参与计数，状态保持。
        sim.set_cpu(3, 5);
        if (const int rc = sim.run(3, 3, cost3, nullptr, 1)) return rc;
        const DitRowSplitStatus measuring = sim.status();
        CHECK(measuring.state == State::kMeasuringEven && measuring.nth == 3 && measuring.samples == 3);
        sim.set_cpu(nth, 20);
        if (const int rc = sim.run(nth, 20, cost.data(), nullptr, 0)) return rc;
        CHECK(same(measuring, sim.status()));
        sim.set_cpu(3, 5);
        if (const int rc = sim.run(3, 1, cost3, nullptr, 1)) return rc;
        CHECK(sim.status().samples == 4);
    }
    return 0;
}

// 评审 1.1：合法线程数变化 3→4→3，两个测量窗内各插入一次，定稿后再切换。
int test_switch_threads() {
    Sim sim;
    sim.setup(1024);
    const double cost3[3] = {250.0, 250.0, 150.0};
    const double cost4[4] = {250.0, 250.0, 150.0, 250.0};
    const double cost9[9] = {100, 100, 100, 100, 100, 100, 100, 100, 100};
    const double cost16[16] = {100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100};
    const std::vector<int64_t> expected = expected_bounds(1024, cost3, 3);
    int rc = 0;
    int calls = 0;
    sim.set_cpu(3, 5);
    if ((rc = sim.run(3, 5, cost3, nullptr, 1))) return rc;
    DitRowSplitStatus snapshot = sim.status();
    CHECK(snapshot.state == State::kMeasuringEven && snapshot.nth == 3 && snapshot.samples == 5);
    // 第一窗中插入 4 线程调用：均分、不测量，计数与状态不变。
    sim.set_cpu(4, 20);
    if ((rc = sim.run(4, 6, cost4, nullptr, 0))) return rc;
    CHECK(same(snapshot, sim.status()));
    sim.set_cpu(3, 5);
    if ((rc = sim.run_until(State::kMeasuringEven, cost3, nullptr, calls))) return rc;
    DitRowSplitStatus s = sim.status();
    CHECK(s.state == State::kMeasuringWeighted && s.nth == 3 && s.reason == Reason::kNone);
    CHECK(s.window_calls[0] == 5 + calls);  // 只有 3 线程的调用计入窗口
    CHECK(bounds_of(s) == expected);
    // 第二窗中插入 4 线程、9 线程调用：均分、不测量，状态不变。
    sim.set_cpu(3, 5);
    if ((rc = sim.run(3, 2, cost3, &expected, 1))) return rc;
    snapshot = sim.status();
    CHECK(snapshot.state == State::kMeasuringWeighted && snapshot.samples == 2);
    sim.set_cpu(4, 20);
    if ((rc = sim.run(4, 5, cost4, nullptr, 0))) return rc;
    sim.set_cpu(9, 30);
    if ((rc = sim.run(9, 5, cost9, nullptr, 0))) return rc;
    CHECK(same(snapshot, sim.status()));
    sim.set_cpu(3, 5);
    if ((rc = sim.run_until(State::kMeasuringWeighted, cost3, &expected, calls))) return rc;
    s = sim.status();
    CHECK(s.state == State::kWeighted && s.reason == Reason::kNone);
    CHECK(bounds_of(s) == expected);  // 第二窗未再快 2%，保留临时边界
    CHECK(s.window_calls[1] == calls + 2);
    const DitRowSplitStatus final_status = s;
    // 定稿后：其他线程数均分且不测量，状态与边界不变；回到 3 线程取最终边界，不再测量。
    sim.set_cpu(4, 20);
    if ((rc = sim.run(4, 3, cost4, nullptr, 0))) return rc;
    sim.set_cpu(9, 30);
    if ((rc = sim.run(9, 3, cost9, nullptr, 0))) return rc;
    sim.set_cpu(16, 40);
    if ((rc = sim.run(16, 3, cost16, nullptr, 0))) return rc;
    CHECK(same(final_status, sim.status()));
    sim.set_cpu(3, 5);
    if ((rc = sim.run(3, 5, cost3, &expected, 0))) return rc;
    CHECK(same(final_status, sim.status()));
    return 0;
}

// 评审 1.2：auto 确定性地走完 均分采样 → 临时加权 → 第二窗复测 → 最终加权，
// 并验证定稿后停止采样。
int test_auto_full_walk() {
    Sim sim;
    sim.setup(1024);
    const double cost[3] = {250.0, 250.0, 150.0};
    const std::vector<int64_t> expected = expected_bounds(1024, cost, 3);
    sim.set_cpu(3, 5);
    // 首次调用后立即收尾：报告为第一窗测量中，不出现边界。
    int rc = sim.run(3, 1, cost, nullptr, 1);
    if (rc) return rc;
    DitRowSplitStatus s = sim.status();
    CHECK(s.state == State::kMeasuringEven && s.nth == 3 && s.samples == 1);
    CHECK(dit_row_split_describe(kK, 1024).find("均分（第一窗测量中，样本 1）") != kNpos);
    CHECK(dit_row_split_report().find("bounds=") == kNpos);
    // 阶段 1：均分采样，按时间（10 ms）结束，未触及 64 次上限。
    int calls = 0;
    if ((rc = sim.run_until(State::kMeasuringEven, cost, nullptr, calls))) return rc;
    s = sim.status();
    CHECK(s.state == State::kMeasuringWeighted && s.nth == 3 && s.reason == Reason::kNone);
    CHECK(s.window_calls[0] == 1 + calls);
    CHECK(s.window_calls[0] >= 8 && s.window_calls[0] < 64);
    CHECK(s.samples == 0);  // 第二窗已清空
    CHECK(bounds_of(s) == expected);
    for (int i = 0; i < 3; ++i) CHECK(s.cpu_mask[i] == (uint64_t{1} << (5 + i)));  // 测量窗观测到的映射
    CHECK(s.even_wall_us > 0.0 && s.gain > 0.15 && s.gain < 0.25);                 // 快核 1.67 倍吞吐，收益约 18%
    CHECK(dit_row_split_describe(kK, 1024).find("临时加权（第二窗测量中") != kNpos);
    // 第二窗的候选边界略有不同，但收益不足 2%，报告必须对应保留的边界。
    const double shifted[3] = {250.0, 250.0, 153.0};
    CHECK(expected_bounds(1024, shifted, 3) != expected);
    if ((rc = sim.run_until(State::kMeasuringWeighted, shifted, &expected, calls))) return rc;
    s = sim.status();
    CHECK(s.state == State::kWeighted && s.reason == Reason::kNone);
    CHECK(bounds_of(s) == expected);
    CHECK(s.window_calls[1] >= 8 && s.window_calls[1] < 64);
    CHECK(s.weighted_wall_us == (expected[3] - expected[2]) * 153.0 / 1000.0);
    CHECK(s.gain == 1.0 - s.weighted_wall_us / s.even_wall_us);
    CHECK(s.weighted_wall_us < s.even_wall_us);
    const std::string line = dit_row_split_describe(kK, 1024);
    CHECK(line.find(" 加权 bounds=") != kNpos && line.find("临时") == kNpos && line.find("cpu=5,6,7") != kNpos);
    // 阶段 3：定稿后停止采样，计数不再变化。
    const int total = s.window_calls[0] + s.window_calls[1];
    if ((rc = sim.run(3, 50, cost, &expected, 0))) return rc;
    s = sim.status();
    CHECK(s.state == State::kWeighted && s.window_calls[0] + s.window_calls[1] == total);
    return 0;
}

// 评审 1.2 / P2：各回退分支都落到确定的原因，回退后全部均分、不再测量。
int test_fallbacks() {
    Sim sim;
    const double cost[3] = {250.0, 250.0, 150.0};
    const double tiny[3] = {1.0, 1.0, 1.0};
    const double frozen[3] = {0.0, 0.0, 0.0};
    const double below[3] = {103.0, 100.0, 100.0};
    const double reach[3] = {104.0, 100.0, 100.0};
    int rc = 0;
    int calls = 0;

    // 时间条件始终不满足：第一窗在 64 次上限结束。
    sim.setup(1024);
    sim.set_cpu(3, 5);
    if ((rc = sim.run_until(State::kMeasuringEven, tiny, nullptr, calls))) return rc;
    DitRowSplitStatus s = sim.status();
    CHECK(calls == 64 && s.state == State::kEven && s.reason == Reason::kGainBelowThreshold);
    CHECK(s.window_calls[0] == 64 && s.gain == 0.0);

    // 时钟读数为零会污染耗时差，须单独诊断。
    sim.setup(1024);
    sim.fake.now = 0;
    if ((rc = sim.run_until(State::kMeasuringEven, cost, nullptr, calls))) return rc;
    CHECK(sim.status().reason == Reason::kClockError);

    // 时钟不走：没有样本，64 次后以样本不足回退。
    sim.setup(1024);
    if ((rc = sim.run_until(State::kMeasuringEven, frozen, nullptr, calls))) return rc;
    s = sim.status();
    CHECK(calls == 64 && s.state == State::kEven && s.reason == Reason::kFewSamples);
    CHECK(s.detail == "样本 0,0,0");

    // 行数少于线程数：m=1 时均分把唯一的行给末线程，前两个线程没有样本。
    sim.setup(1);
    if ((rc = sim.run_until(State::kMeasuringEven, cost, nullptr, calls))) return rc;
    s = sim.status();
    CHECK(s.state == State::kEven && s.reason == Reason::kFewRows);

    // 测量窗内线程迁移。
    sim.setup(1024);
    sim.fake.cpu = {5, kMigrate, 7};
    if ((rc = sim.run_until(State::kMeasuringEven, cost, nullptr, calls))) return rc;
    s = sim.status();
    CHECK(s.state == State::kEven && s.reason == Reason::kCpuUnstable);
    CHECK(s.detail == "线程 1 在窗内跨 2 个 CPU");
    CHECK(s.cpu_mask[1] == ((uint64_t{1} << 6) | (uint64_t{1} << 7)));
    CHECK(dit_row_split_describe(kK, 1024).find("均分（测量窗内线程映射不稳定：线程 1 在窗内跨 2 个 CPU）") != kNpos);
    if ((rc = sim.run(3, 5, cost, nullptr, 0))) return rc;
    CHECK(same(s, sim.status()));

    // 两个线程号落在同一 CPU。
    sim.setup(1024);
    sim.fake.cpu = {5, 6, 6};
    if ((rc = sim.run_until(State::kMeasuringEven, cost, nullptr, calls))) return rc;
    s = sim.status();
    CHECK(s.state == State::kEven && s.reason == Reason::kCpuUnstable);
    CHECK(s.detail == "线程 1 与线程 2 同在 CPU 6");
    if ((rc = sim.run(3, 5, cost, nullptr, 0))) return rc;
    CHECK(same(s, sim.status()));

    // CPU 编号未知。
    sim.setup(1024);
    sim.fake.cpu = {5, -1, 7};
    if ((rc = sim.run_until(State::kMeasuringEven, cost, nullptr, calls))) return rc;
    s = sim.status();
    CHECK(s.state == State::kEven && s.reason == Reason::kCpuUnstable);
    CHECK(s.detail == "线程 1 的 CPU 编号未知" && s.cpu_mask[1] == kDitRowSplitCpuUnknown);
    CHECK(dit_row_split_describe(kK, 1024).find("cpu=5,未知,7") != kNpos);
    sim.setup(1024);
    sim.fake.cpu = {63, 6, 7};  // 超出 0～62 的编号同样记为未知
    if ((rc = sim.run_until(State::kMeasuringEven, cost, nullptr, calls))) return rc;
    s = sim.status();
    CHECK(s.state == State::kEven && s.reason == Reason::kCpuUnstable && s.cpu_mask[0] == kDitRowSplitCpuUnknown);

    // CPU 31、62 是合法编号，不与未知标记冲突：正常进入临时加权。
    sim.setup(1024);
    sim.fake.cpu = {31, 62, 7};
    if ((rc = sim.run_until(State::kMeasuringEven, cost, nullptr, calls))) return rc;
    s = sim.status();
    CHECK(s.state == State::kMeasuringWeighted && s.reason == Reason::kNone);
    CHECK(s.cpu_mask[0] == (uint64_t{1} << 31) && s.cpu_mask[1] == (uint64_t{1} << 62) &&
          s.cpu_mask[2] == (uint64_t{1} << 7));
    CHECK(dit_row_split_describe(kK, 1024).find("cpu=31,62,7") != kNpos);

    // 预计收益低于 2%：保持均分。
    sim.setup(1024);
    sim.set_cpu(3, 5);
    if ((rc = sim.run_until(State::kMeasuringEven, below, nullptr, calls))) return rc;
    s = sim.status();
    CHECK(s.state == State::kEven && s.reason == Reason::kGainBelowThreshold);
    CHECK(s.gain > 0.0 && s.gain < 0.02);
    CHECK(s.detail.find("预计收益 ") == 0);
    CHECK(dit_row_split_describe(kK, 1024).find("均分（预计收益不足 2%：预计收益 ") != kNpos);
    if ((rc = sim.run(3, 5, below, nullptr, 0))) return rc;
    CHECK(same(s, sim.status()));

    // 预计收益达到 2%：发布临时边界。
    sim.setup(1024);
    if ((rc = sim.run_until(State::kMeasuringEven, reach, nullptr, calls))) return rc;
    s = sim.status();
    CHECK(s.state == State::kMeasuringWeighted && s.reason == Reason::kNone);
    CHECK(s.gain >= 0.02 && bounds_of(s) == expected_bounds(1024, reach, 3));

    // 第二窗内线程迁移：整体回退均分，临时边界作废。
    sim.setup(1024);
    sim.set_cpu(3, 5);
    if ((rc = sim.run_until(State::kMeasuringEven, cost, nullptr, calls))) return rc;
    CHECK(sim.status().state == State::kMeasuringWeighted);
    const std::vector<int64_t> provisional = bounds_of(sim.status());  // 第二窗仍在临时边界上运行
    sim.fake.cpu = {5, 6, kMigrate};
    if ((rc = sim.run_until(State::kMeasuringWeighted, cost, &provisional, calls))) return rc;
    s = sim.status();
    CHECK(s.state == State::kEven && s.reason == Reason::kCpuUnstable);
    CHECK(s.detail == "线程 2 在窗内跨 2 个 CPU");
    CHECK(dit_row_split_describe(kK, 1024).find("bounds=") == kNpos);  // 无效边界不展示
    if ((rc = sim.run(3, 5, cost, nullptr, 0))) return rc;
    CHECK(same(s, sim.status()));
    return 0;
}

int test_force() {
    Sim sim;
    sim.setup(1024);
    const double cost[3] = {250.0, 250.0, 150.0};
    const double cost4[4] = {250.0, 250.0, 150.0, 250.0};
    sim.set_cpu(3, 5);
    // auto 且已请求绑核时强制边界：各线程直接拿到指定区间，不测量。
    for (const std::vector<int64_t>& bounds :
         {std::vector<int64_t>{0, 1, 2, 1024}, std::vector<int64_t>{0, 1022, 1023, 1024}}) {
        CHECK(dit_row_split_force_for_test(kK, 1024, 3, bounds.data()));
        DitRowSplitStatus s = sim.status();
        CHECK(s.state == State::kWeighted && s.reason == Reason::kNone && s.nth == 3);
        CHECK(bounds_of(s) == bounds);
        if (const int rc = sim.run(3, 4, cost, &bounds, 0)) return rc;
        const std::string line = dit_row_split_describe(kK, 1024);
        CHECK(line.find(" 加权 bounds=" + join(bounds) + " ns_per_row=") != kNpos);
        CHECK(line.find("cpu=") == kNpos);  // 强制边界未经测量，没有映射
    }
    DitRowSplitStatus before = sim.status();
    const int64_t not_increasing[4] = {0, 5, 5, 1024};
    const int64_t wrong_end[4] = {0, 1, 2, 1023};
    const int64_t wrong_start[4] = {1, 2, 3, 1024};
    const int64_t nine[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 1024};
    const int64_t one[2] = {0, 1024};
    const std::vector<int64_t> last_heavy = {0, 1, 2, 1024};
    // 非法边界与未登记形状被拒绝，且不改变已发布的状态。
    CHECK(!dit_row_split_force_for_test(kK, 1024, 3, not_increasing));
    CHECK(!dit_row_split_force_for_test(kK, 1024, 3, wrong_end));
    CHECK(!dit_row_split_force_for_test(kK, 1024, 3, wrong_start));
    CHECK(!dit_row_split_force_for_test(kK, 1024, 9, nine));
    CHECK(!dit_row_split_force_for_test(kK, 1024, 1, one));
    CHECK(!dit_row_split_force_for_test(kK, 1024, 3, nullptr));
    CHECK(!dit_row_split_force_for_test(kK, 7, 3, last_heavy.data()));
    CHECK(same(before, sim.status()));
    // 强制后其他线程数仍均分、不测量。
    sim.set_cpu(4, 20);
    if (const int rc = sim.run(4, 3, cost4, nullptr, 0)) return rc;
    CHECK(same(before, sim.status()));
    return 0;
}

}  // namespace

int main() {
    unsetenv("VOXCPM_DIT_ROW_SPLIT");
    const struct {
        const char* name;
        int (*fn)();
    } tests[] = {
        {"边界纯函数", test_bounds},
        {"开关解析", test_parse},
        {"配置分支", test_config},
        {"超限线程数", test_over_limit_threads},
        {"合法线程数切换", test_switch_threads},
        {"auto 全流程", test_auto_full_walk},
        {"回退分支", test_fallbacks},
        {"强制边界", test_force},
    };
    for (const auto& t : tests) {
        const int before = g_checks;
        if (const int rc = t.fn()) {
            std::fprintf(stderr, "FAIL dit-row-split %s：断言行 %d\n", t.name, rc);
            return rc;
        }
        std::fprintf(stderr, "[dit-row-split-test] %s：%d checks\n", t.name, g_checks - before);
    }
    dit_row_split_set_probe_for_test(nullptr);
    std::printf("PASS dit-row-split: %d checks\n", g_checks);
    return 0;
}
