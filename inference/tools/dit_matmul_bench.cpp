/**
 * @file dit_matmul_bench.cpp
 * @brief DiT 五列 F16 matmul 微基准
 *
 * 复用生产 dit_mul_mat（FMLAL custom op）与 dit-matmul-test 的输入生成方式，
 * 不维护第二份内核。每种形状分别构建：
 *   - 通用 ggml_mul_mat 图；
 *   - 现有 FMLAL 含 cast 图；
 *   - 单独 cast 图（单节点，作为转换开销参照）。
 *
 * 计时区间只包住 backend.compute；初始化、权重/输入生成、alloc_graph、输出
 * 拷贝和校验全部排除。FMLAL 纯内核时间来自 custom op 任务入口/出口的
 * 逐线程时间戳，不用两个独立图耗时相减冒充。
 *
 * 真实蒸馏 DiT 中每 patch 命中 FMLAL 的形状（C 组实测，10 步 × 4 层）：
 *   - 1024x1024：q_proj/o_proj，8 次/步 → 80 次/patch；
 *   - 1024x128：k_proj/v_proj（GQA 2 个 KV 头 × 64），8 次/步 → 80 次/patch；
 *   - 1024x4096：仅第 0 层 F16 Gate/Up，2 次/步 → 20 次/patch；
 *   - 4096x1024：仅第 0 层 F16 Down，1 次/步 → 10 次/patch。
 * 合计 190 次/patch。
 * 第 1～3 层 Gate/Up/Down 为 Q8_0，走通用路径；out_proj 的输入不是 5 列，
 * 也走通用路径。可用 --shapes KxM:calls 覆盖为 C 组实测频次。
 *
 * 输出行分配（P0-2）：--split off|even|auto，缺省取 VOXCPM_DIT_ROW_SPLIT 或平台默认。
 * auto 仅在 --pin 固定线程→CPU 映射时生效，否则保持均分并在报告里说明原因。
 *
 * 用法：
 *   voxcpm-dit-matmul-bench [--threads 3] [--shapes 1024x1024:160,...]
 *       [--warmup 20] [--batches 5] [--reps 100] [--rotate] [--weights N]
 *       [--out-csv path] [--trace-csv path] [--cpu-csv path] [--pin 5,6,7]
 *       [--split off|even|auto]
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "ggml-cpu.h"
#include "src/dit-matmul-split.h"
#include "src/dit-matmul-trace.h"
#include "src/dit-matmul.h"
#include "voxcpm/backend.h"
#include "voxcpm/context.h"

using Clock = std::chrono::steady_clock;

namespace {

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(std::ceil(p * static_cast<double>(v.size())));
    if (idx > 0) idx -= 1;
    if (idx >= v.size()) idx = v.size() - 1;
    return v[idx];
}

std::string join_values(const std::vector<double>& v) {
    std::ostringstream oss;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) oss << '|';
        oss << v[i];
    }
    return oss.str();
}

std::string num(double v) {
    std::ostringstream oss;
    oss << v;
    return oss.str();
}

void write_csv_row(std::ofstream& out, const std::vector<std::string>& fields) {
    for (size_t i = 0; i < fields.size(); ++i) {
        if (i > 0) out << ',';
        out << fields[i];
    }
    out << '\n';
}

struct ShapeSpec {
    int k = 0;
    int m = 0;
    int calls_per_patch = 0;  // 真实 DiT 图中该形状每 patch 的调用次数
};

struct GraphSet {
    std::unique_ptr<voxcpm::VoxCPMContext> ctx;
    ggml_tensor* w = nullptr;
    ggml_tensor* x = nullptr;
    ggml_tensor* out = nullptr;
    ggml_cgraph* graph = nullptr;
    ggml_backend_buffer_t weight_buffer = nullptr;
    int k = 0;
    int m = 0;
    int weight_index = 0;
    bool fmlal = false;

    ~GraphSet() {
        if (weight_buffer != nullptr) ggml_backend_buffer_free(weight_buffer);
    }
};

struct Variant {
    const char* name = "";
    std::unique_ptr<voxcpm::VoxCPMBackend> backend;
    std::vector<std::unique_ptr<GraphSet>> graphs;  // shape_index * graphs_per_shape + weight_index
    int graphs_per_shape = 1;
};

const char* fmlal_reason(const GraphSet& g) {
    if (g.fmlal) return "selected";
    if (const char* mode = std::getenv("VOXCPM_DIT_FMLAL"))
        if (std::strcmp(mode, "off") == 0) return "VOXCPM_DIT_FMLAL=off";
#if !defined(__aarch64__) || !defined(__linux__) || !defined(__ARM_FEATURE_FP16_FML)
    return "host lacks aarch64 FP16FML";
#else
    return "shape/eligibility fallback";
#endif
}

std::unique_ptr<GraphSet> build_graph(voxcpm::VoxCPMBackend& backend, int k, int m, int weight_index, bool fmlal,
                                      bool cast_only) {
    auto g = std::make_unique<GraphSet>();
    g->k = k;
    g->m = m;
    g->weight_index = weight_index;
    g->fmlal = fmlal;
    g->ctx = std::make_unique<voxcpm::VoxCPMContext>(voxcpm::ContextType::Graph, 128, 256);
    g->x = g->ctx->new_tensor_2d(GGML_TYPE_F32, k, 5);
    ggml_set_input(g->x);
    ggml_context* raw = g->ctx->raw_context();

    if (cast_only) {
        g->out = ggml_cast(raw, g->x, GGML_TYPE_F16);
    } else {
        g->w = g->ctx->new_tensor_2d(GGML_TYPE_F16, k, m);
        // 权重放入持久 buffer（模拟生产 WeightStore），不占 gallocr arena。
        const size_t bytes = ggml_nbytes(g->w);
        g->weight_buffer = ggml_backend_alloc_buffer(backend.raw_backend(), bytes + 256);
        if (g->weight_buffer == nullptr) throw std::runtime_error("weight buffer alloc failed");
        const size_t alloc_size = ggml_backend_buffer_get_alloc_size(g->weight_buffer, g->w);
        if (alloc_size > bytes + 256) throw std::runtime_error("unexpected weight alloc size");
        void* base = ggml_backend_buffer_get_base(g->weight_buffer);
        if (ggml_backend_tensor_alloc(g->weight_buffer, g->w, base) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("weight tensor alloc failed");
        g->out = fmlal ? voxcpm::dit_mul_mat(raw, g->w, g->x) : ggml_mul_mat(raw, g->w, g->x);
        g->fmlal = fmlal && g->out->op == GGML_OP_CUSTOM;
    }
    ggml_set_output(g->out);
    g->graph = g->ctx->new_graph();
    g->ctx->build_forward(g->graph, g->out);
    backend.reserve_compute_memory(g->graph, "dit-matmul-bench");
    return g;
}

std::vector<ggml_fp16_t> make_weight(int k, int m, uint32_t seed) {
    std::vector<ggml_fp16_t> w(static_cast<size_t>(k) * static_cast<size_t>(m));
    uint32_t state = seed;
    for (auto& v : w) {
        state = state * 1664525u + 1013904223u;
        v = ggml_fp32_to_fp16((static_cast<int>(state >> 8) - 8388608) / 8388608.f);
    }
    return w;
}

void fill_input(std::vector<float>& x, int k, uint32_t seed, float scale) {
    x.resize(static_cast<size_t>(k) * 5);
    uint32_t state = seed;
    for (auto& v : x) {
        state = state * 1664525u + 1013904223u;
        v = scale * ((static_cast<int>(state >> 8) - 8388608) / 8388608.f);
    }
}

void compute_copy(voxcpm::VoxCPMBackend& backend, GraphSet& g, const std::vector<float>& input,
                  std::vector<uint8_t>& out) {
    backend.alloc_graph(g.graph, "dit-matmul-bench");
    backend.tensor_set(g.x, input.data(), 0, input.size() * sizeof(float));
    if (backend.compute(g.graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("compute failed");
    out.resize(ggml_nbytes(g.out));
    backend.tensor_get(g.out, out.data(), 0, out.size());
}

struct Timing {
    std::vector<double> ms;                     // 全部样本
    std::vector<std::vector<double>> batch_ms;  // 每批样本
    std::vector<double> batch_p50, batch_p95;
    double p50 = 0.0, p95 = 0.0, mean = 0.0;
    double rows_per_s = 0.0;
};

Timing time_variant(Variant& v, const ShapeSpec& s, int shape_index, int warmup, int batches, int reps, bool trace) {
    Timing t;
    std::vector<float> input;
    std::vector<uint8_t> dummy;
    auto run_one = [&](bool timed, int call_index) {
        const int wi = v.graphs_per_shape > 1 ? call_index % v.graphs_per_shape : 0;
        GraphSet& g = *v.graphs[static_cast<size_t>(shape_index) * v.graphs_per_shape + wi];
        // 输入更新与 alloc_graph 在计时区间外。
        fill_input(input, s.k, 42u + static_cast<uint32_t>(call_index), 1.0f);
        v.backend->alloc_graph(g.graph, "dit-matmul-bench");
        v.backend->tensor_set(g.x, input.data(), 0, input.size() * sizeof(float));
        if (trace && timed) voxcpm::dit_thread_trace_begin_call(static_cast<uint64_t>(shape_index), call_index);
        const auto t0 = Clock::now();
        if (v.backend->compute(g.graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("compute failed");
        const auto t1 = Clock::now();
        if (trace && timed) voxcpm::dit_thread_trace_end_call();
        // 输出立即拷出，避免下一张图覆盖共享 arena。
        dummy.resize(ggml_nbytes(g.out));
        v.backend->tensor_get(g.out, dummy.data(), 0, dummy.size());
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    for (int i = 0; i < warmup; ++i) (void)run_one(false, i);
    for (int b = 0; b < batches; ++b) {
        std::vector<double> batch;
        batch.reserve(static_cast<size_t>(reps));
        for (int r = 0; r < reps; ++r) {
            const double ms = run_one(true, b * reps + r);
            batch.push_back(ms);
            t.ms.push_back(ms);
        }
        t.batch_ms.push_back(std::move(batch));
        t.batch_p50.push_back(percentile(t.batch_ms.back(), 0.50));
        t.batch_p95.push_back(percentile(t.batch_ms.back(), 0.95));
    }
    if (!t.ms.empty()) {
        t.p50 = percentile(t.ms, 0.50);
        t.p95 = percentile(t.ms, 0.95);
        t.mean = std::accumulate(t.ms.begin(), t.ms.end(), 0.0) / static_cast<double>(t.ms.size());
        const double seconds = std::accumulate(t.ms.begin(), t.ms.end(), 0.0) / 1000.0;
        t.rows_per_s = seconds > 0.0 ? static_cast<double>(s.m) * static_cast<double>(t.ms.size()) / seconds : 0.0;
    }
    return t;
}

struct CallMetrics {
    std::vector<const voxcpm::DitThreadTraceSample*> tasks;
    bool invalid = false;
    bool duplicate = false;
    int node = -1;
    int k = 0, m = 0;
    uint64_t run = 0;
    int patch = 0;
};

std::vector<CallMetrics> collect_calls(const std::vector<voxcpm::DitThreadTraceSample>& samples, int threads) {
    std::map<std::string, CallMetrics> by_call;
    for (const auto& s : samples) {
        std::ostringstream key;
        key << s.run << ':' << s.patch << ':' << s.node;
        CallMetrics& c = by_call[key.str()];
        if (c.tasks.empty()) {
            c.tasks.resize(threads);
            c.run = s.run;
            c.patch = s.patch;
            c.node = s.node;
            c.k = s.k;
            c.m = s.m;
        }
        if (s.nth != threads || s.ith < 0 || s.ith >= threads) {
            c.invalid = true;
            continue;
        }
        if (c.tasks[s.ith]) c.duplicate = true;
        c.tasks[s.ith] = &s;
    }
    std::vector<CallMetrics> out;
    out.reserve(by_call.size());
    for (auto& kv : by_call) out.push_back(std::move(kv.second));
    std::sort(out.begin(), out.end(), [](const CallMetrics& a, const CallMetrics& b) {
        if (a.run != b.run) return a.run < b.run;
        if (a.patch != b.patch) return a.patch < b.patch;
        return a.node < b.node;
    });
    return out;
}

struct CpuAgg {
    double rows = 0.0;
    double ns = 0.0;
    uint64_t samples = 0;
};

struct TraceSummary {
    double kernel_p50_ms = 0.0;
    double kernel_p95_ms = 0.0;
    double compute_p50_ms = 0.0;  // max(单线程 t_end-t_begin)，不含启动偏差
    double compute_p95_ms = 0.0;
    double start_skew_p50_ms = 0.0;
    double completion_skew_p50_ms = 0.0;
    double ideal_p50_ms = 0.0;
    double visible_idle_p50_ms = 0.0;
    uint64_t calls = 0;
    uint64_t complete_calls = 0;  // 三个线程记录齐全且无重复
    uint64_t incomplete_calls = 0;
    uint64_t duplicate_thread_calls = 0;
    uint64_t zero_row_samples = 0;
    uint64_t bad_time_samples = 0;
    uint64_t migrated_samples = 0;     // 起止 CPU 不同的记录
    uint64_t unknown_cpu_samples = 0;  // CPU 编号未知（sched_getcpu 返回 -1）
    std::map<int, CpuAgg> by_cpu;      // 仅起止 CPU 相同且线程记录齐全的样本
    std::map<int, double> rows_per_s_by_cpu;
};

TraceSummary summarize_trace(const std::vector<voxcpm::DitThreadTraceSample>& samples, int threads) {
    TraceSummary sum;
    const auto calls = collect_calls(samples, threads);
    std::vector<double> kernel, compute, start_skew, completion_skew, ideal, idle;
    for (const auto& c : calls) {
        ++sum.calls;
        if (c.duplicate) {
            ++sum.duplicate_thread_calls;
            continue;
        }
        if (c.invalid || std::find(c.tasks.begin(), c.tasks.end(), nullptr) != c.tasks.end()) {
            ++sum.incomplete_calls;
            continue;
        }
        if (std::any_of(c.tasks.begin(), c.tasks.end(),
                        [](const auto* t) { return t->t_begin_ns <= 0 || t->t_end_ns <= t->t_begin_ns; })) {
            ++sum.bad_time_samples;
            continue;
        }
        ++sum.complete_calls;
        int64_t min_begin = c.tasks[0]->t_begin_ns, max_begin = c.tasks[0]->t_begin_ns;
        int64_t min_end = c.tasks[0]->t_end_ns, max_end = c.tasks[0]->t_end_ns;
        for (int i = 1; i < threads; ++i) {
            min_begin = std::min(min_begin, c.tasks[i]->t_begin_ns);
            max_begin = std::max(max_begin, c.tasks[i]->t_begin_ns);
            min_end = std::min(min_end, c.tasks[i]->t_end_ns);
            max_end = std::max(max_end, c.tasks[i]->t_end_ns);
        }
        kernel.push_back(static_cast<double>(max_end - min_begin) / 1e6);
        double max_thread_ns = 0.0;
        for (int i = 0; i < threads; ++i)
            max_thread_ns = std::max(max_thread_ns, static_cast<double>(c.tasks[i]->t_end_ns - c.tasks[i]->t_begin_ns));
        if (max_thread_ns > 0.0) compute.push_back(max_thread_ns / 1e6);
        start_skew.push_back(static_cast<double>(max_begin - min_begin) / 1e6);
        completion_skew.push_back(static_cast<double>(max_end - min_end) / 1e6);
        double throughput = 0.0;  // rows / ns
        for (int i = 0; i < threads; ++i) {
            const double ns = static_cast<double>(c.tasks[i]->t_end_ns - c.tasks[i]->t_begin_ns);
            const int64_t rows = c.tasks[i]->row_end - c.tasks[i]->row_begin;

            if (rows <= 0) {
                ++sum.zero_row_samples;
                continue;
            }
            idle.push_back(static_cast<double>(max_end - c.tasks[i]->t_end_ns) / 1e6);
            throughput += static_cast<double>(rows) / ns;
            if (c.tasks[i]->cpu_begin < 0 || c.tasks[i]->cpu_end < 0) {
                ++sum.unknown_cpu_samples;
                continue;
            }
            if (c.tasks[i]->cpu_begin != c.tasks[i]->cpu_end) {
                ++sum.migrated_samples;
                continue;
            }
            CpuAgg& agg = sum.by_cpu[c.tasks[i]->cpu_begin];
            agg.rows += static_cast<double>(rows);
            agg.ns += ns;
            ++agg.samples;
        }
        if (throughput > 0.0) ideal.push_back(static_cast<double>(c.m) / throughput / 1e6);
    }
    if (!kernel.empty()) {
        sum.kernel_p50_ms = percentile(kernel, 0.50);
        sum.kernel_p95_ms = percentile(kernel, 0.95);
    }
    if (!compute.empty()) {
        sum.compute_p50_ms = percentile(compute, 0.50);
        sum.compute_p95_ms = percentile(compute, 0.95);
    }
    if (!start_skew.empty()) sum.start_skew_p50_ms = percentile(start_skew, 0.50);
    if (!completion_skew.empty()) sum.completion_skew_p50_ms = percentile(completion_skew, 0.50);
    if (!ideal.empty()) sum.ideal_p50_ms = percentile(ideal, 0.50);
    if (!idle.empty()) sum.visible_idle_p50_ms = percentile(idle, 0.50);
    // 按形状按核聚合：sum(rows) * 1e9 / sum(ns)，而不是把 rows/ns 累加。
    for (const auto& kv : sum.by_cpu) {
        if (kv.second.ns > 0.0) sum.rows_per_s_by_cpu[kv.first] = kv.second.rows * 1e9 / kv.second.ns;
    }
    return sum;
}

bool parse_shapes(const std::string& text, std::vector<ShapeSpec>& shapes) {
    shapes.clear();
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        const size_t x = item.find('x');
        if (x == std::string::npos) return false;
        ShapeSpec s;
        s.k = std::atoi(item.substr(0, x).c_str());
        const size_t colon = item.find(':', x);
        s.m = std::atoi(item.substr(x + 1, colon == std::string::npos ? std::string::npos : colon - x - 1).c_str());
        if (colon != std::string::npos) s.calls_per_patch = std::atoi(item.substr(colon + 1).c_str());
        if (s.k <= 0 || s.m <= 0) return false;
        shapes.push_back(s);
    }
    return !shapes.empty();
}

bool parse_pin(const std::string& text, int* cpus, int n) {
    std::stringstream ss(text);
    std::string item;
    int i = 0;
    while (std::getline(ss, item, ',')) {
        if (i >= n || item.empty() || item.find_first_not_of("0123456789") != std::string::npos) return false;
        const long cpu = std::strtol(item.c_str(), nullptr, 10);
        if (cpu >= GGML_MAX_N_THREADS || (i && cpu <= cpus[i - 1])) return false;
        cpus[i++] = static_cast<int>(cpu);
    }
    return i == n && text.back() != ',';
}

}  // namespace

int main(int argc, char** argv) {
    int threads = 3;
    int warmup = 20;
    int batches = 5;
    int reps = 100;
    int n_weights = 1;
    bool rotate = false;
    // 蒸馏实际路径的默认频次（C 组实测）：q/o=80，k/v=80，Gate/Up=20，Down=10。
    std::string shape_text = "1024x1024:80,1024x128:80,1024x4096:20,4096x1024:10";
    std::string out_csv, trace_csv, cpu_csv, raw_csv, pin_text;
    voxcpm::DitRowSplitMode split = voxcpm::dit_row_split_env();

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc)
            threads = std::atoi(argv[++i]);
        else if (a == "--shapes" && i + 1 < argc)
            shape_text = argv[++i];
        else if (a == "--warmup" && i + 1 < argc)
            warmup = std::atoi(argv[++i]);
        else if (a == "--batches" && i + 1 < argc)
            batches = std::atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc)
            reps = std::atoi(argv[++i]);
        else if (a == "--weights" && i + 1 < argc)
            n_weights = std::atoi(argv[++i]);
        else if (a == "--rotate")
            rotate = true;
        else if (a == "--out-csv" && i + 1 < argc)
            out_csv = argv[++i];
        else if (a == "--trace-csv" && i + 1 < argc)
            trace_csv = argv[++i];
        else if (a == "--cpu-csv" && i + 1 < argc)
            cpu_csv = argv[++i];
        else if (a == "--raw-csv" && i + 1 < argc)
            raw_csv = argv[++i];
        else if (a == "--pin" && i + 1 < argc)
            pin_text = argv[++i];
        else if (a == "--split" && i + 1 < argc) {
            if (!voxcpm::dit_row_split_parse(argv[++i], &split)) {
                std::fprintf(stderr, "--split 取值须为 off|even|auto\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "未知参数或缺少值: %s\n", a.c_str());
            return 2;
        }
    }
    if (rotate && n_weights == 1) n_weights = 4;
    if (threads <= 0 || threads > 64 || warmup < 0 || batches <= 0 || reps <= 0 || n_weights <= 0) {
        std::fprintf(stderr, "参数无效\n");
        return 2;
    }
    std::vector<ShapeSpec> shapes;
    if (!parse_shapes(shape_text, shapes)) {
        std::fprintf(stderr, "--shapes 解析失败\n");
        return 2;
    }

    int pin_cpus[64] = {};
    const bool pin = !pin_text.empty();
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> pool(nullptr, ggml_threadpool_free);
    if (pin) {
        if (threads < 2 || !parse_pin(pin_text, pin_cpus, threads)) {
            std::fprintf(stderr, "--pin 需要按升序指定与线程数相同的 CPU，至少两个\n");
            return 2;
        }
        auto params = ggml_threadpool_params_default(threads);
        params.strict_cpu = true;
        for (int i = 0; i < threads; ++i) params.cpumask[pin_cpus[i]] = true;
        pool.reset(ggml_threadpool_new(&params));
        if (!pool) return 1;
    }

    std::fprintf(stderr, "[bench] threads=%d shapes=%s weights=%d rotate=%d warmup=%d batches=%d reps=%d pin=%s\n",
                 threads, shape_text.c_str(), n_weights, rotate ? 1 : 0, warmup, batches, reps,
                 pin ? pin_text.c_str() : "none");

    Variant generic, fmlal, cast;
    generic.name = "generic";
    fmlal.name = "fmlal";
    cast.name = "cast";
    generic.backend = std::make_unique<voxcpm::VoxCPMBackend>(threads);
    fmlal.backend = std::make_unique<voxcpm::VoxCPMBackend>(threads);
    cast.backend = std::make_unique<voxcpm::VoxCPMBackend>(threads);
    // 三种基线从正确性检查开始就串行复用同一线程池。
    if (pool) {
        for (auto* v : {&generic, &fmlal, &cast})
            ggml_backend_cpu_set_threadpool(v->backend->raw_backend(), pool.get());
    }
    generic.graphs_per_shape = n_weights;
    fmlal.graphs_per_shape = n_weights;
    cast.graphs_per_shape = 1;

    std::vector<std::vector<ggml_fp16_t>> host_weights(shapes.size() * static_cast<size_t>(n_weights));
    for (size_t si = 0; si < shapes.size(); ++si) {
        for (int wi = 0; wi < n_weights; ++wi) {
            host_weights[si * static_cast<size_t>(n_weights) + wi] =
                make_weight(shapes[si].k, shapes[si].m, 42u + static_cast<uint32_t>(si * 101 + wi));
        }
    }

    try {
        for (size_t si = 0; si < shapes.size(); ++si) {
            const ShapeSpec& s = shapes[si];
            for (int wi = 0; wi < n_weights; ++wi) {
                generic.graphs.push_back(build_graph(*generic.backend, s.k, s.m, wi, false, false));
                fmlal.graphs.push_back(build_graph(*fmlal.backend, s.k, s.m, wi, true, false));
                const auto& w = host_weights[si * static_cast<size_t>(n_weights) + wi];
                generic.backend->tensor_set(generic.graphs.back()->w, w.data(), 0, w.size() * sizeof(ggml_fp16_t));
                fmlal.backend->tensor_set(fmlal.graphs.back()->w, w.data(), 0, w.size() * sizeof(ggml_fp16_t));
            }
            cast.graphs.push_back(build_graph(*cast.backend, s.k, s.m, 0, false, true));
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[bench] 构建失败: %s\n", e.what());
        return 1;
    }
    // 行分配在图构建登记形状后配置：--pin 时线程号与 CPU 一一对应，auto 才生效。
    voxcpm::dit_row_split_configure(split, pin && threads <= voxcpm::kDitRowSplitMaxThreads);
    std::fprintf(stderr, "[bench] split=%s pin_requested=%d\n", voxcpm::dit_row_split_mode_name(split), pin ? 1 : 0);

    // ---- 正确性：有限值与逐字节输出 ----
    int checks = 0;
    std::vector<float> input;
    std::vector<uint8_t> out_generic, out_fmlal;
    for (size_t si = 0; si < shapes.size(); ++si) {
        const ShapeSpec& s = shapes[si];
        for (int wi = 0; wi < n_weights; ++wi) {
            fill_input(input, s.k, 7u + static_cast<uint32_t>(si * 13 + wi), 1.0f);
            GraphSet& gg = *generic.graphs[si * static_cast<size_t>(n_weights) + wi];
            GraphSet& gf = *fmlal.graphs[si * static_cast<size_t>(n_weights) + wi];
            compute_copy(*generic.backend, gg, input, out_generic);
            compute_copy(*fmlal.backend, gf, input, out_fmlal);
            if (out_generic.size() != out_fmlal.size() || out_generic.empty()) {
                std::fprintf(stderr, "[bench] 输出大小不一致 k=%d m=%d\n", s.k, s.m);
                return 1;
            }
            if (gg.out->type == GGML_TYPE_F32) {
                const auto* f = reinterpret_cast<const float*>(out_generic.data());
                for (size_t j = 0; j < out_generic.size() / sizeof(float); ++j)
                    if (!std::isfinite(f[j])) {
                        std::fprintf(stderr, "[bench] 非有限值 k=%d m=%d\n", s.k, s.m);
                        return 1;
                    }
            }
            if (std::memcmp(out_generic.data(), out_fmlal.data(), out_generic.size()) != 0) {
                std::fprintf(stderr, "[bench] 逐字节不一致 k=%d m=%d wi=%d\n", s.k, s.m, wi);
                return 1;
            }
            ++checks;
        }
        GraphSet& gc = *cast.graphs[si];
        fill_input(input, s.k, 99u + static_cast<uint32_t>(si), 1.0f);
        compute_copy(*cast.backend, gc, input, out_generic);
        if (gc.out->type == GGML_TYPE_F16) {
            const auto* h = reinterpret_cast<const ggml_fp16_t*>(out_generic.data());
            for (size_t j = 0; j < out_generic.size() / sizeof(ggml_fp16_t); ++j)
                if (!std::isfinite(ggml_fp16_to_fp32(h[j]))) {
                    std::fprintf(stderr, "[bench] cast 非有限值 k=%d m=%d\n", s.k, s.m);
                    return 1;
                }
        }
    }
    bool any_fmlal = false;
    for (const auto& g : fmlal.graphs) any_fmlal = any_fmlal || g->fmlal;
    std::fprintf(stderr, "[bench] correctness ok: %d weight/shape checks, fmlal_selected=%d\n", checks,
                 any_fmlal ? 1 : 0);

    // ---- 计时：先不采样（与 A 组口径一致），再单独采样取纯内核时间 ----
    std::ofstream csv;
    if (!out_csv.empty()) {
        csv.open(out_csv, std::ios::trunc);
        if (!csv) {
            std::fprintf(stderr, "[bench] 无法写出 %s\n", out_csv.c_str());
            return 1;
        }
        csv << "shape,variant,fmlal,n_weights,calls_per_patch,p50_ms,p95_ms,mean_ms,rows_per_s,"
               "batch_p50_ms,batch_p95_ms,kernel_p50_ms,kernel_p95_ms,compute_p50_ms,compute_p95_ms,"
               "start_skew_p50_ms,completion_skew_p50_ms,ideal_p50_ms,visible_idle_p50_ms,weighted_ms_per_patch,weight_"
               "mib,split\n";
    }
    std::ofstream cpu_out;
    if (!cpu_csv.empty()) {
        cpu_out.open(cpu_csv, std::ios::trunc);
        if (!cpu_out) {
            std::fprintf(stderr, "[bench] 无法写出 %s\n", cpu_csv.c_str());
            return 1;
        }
        cpu_out << "shape,cpu,samples,rows,ns,rows_per_s\n";
    }
    std::ofstream raw_out;
    if (!raw_csv.empty()) {
        raw_out.open(raw_csv, std::ios::trunc);
        if (!raw_out) {
            std::fprintf(stderr, "[bench] 无法写出 %s\n", raw_csv.c_str());
            return 1;
        }
        raw_out << "shape,variant,batch,rep,ms\n";
    }

    // 采样只在诊断构建中可用；一次启用覆盖全部形状，CSV 只写一次。
    voxcpm::DitThreadTraceConfig tcfg;
    tcfg.csv_path = trace_csv;
    tcfg.n_threads = threads;
    tcfg.sample_every = 1;
    tcfg.max_samples_per_thread = 1u << 16;
    const bool trace_enabled = voxcpm::dit_thread_trace_enable(tcfg);
    if (!trace_enabled && !trace_csv.empty()) {
        std::fprintf(stderr, "[bench] trace 初始化失败，无法写出 %s\n", trace_csv.c_str());
        return 1;
    }

    double weighted_ms_per_patch = 0.0;
    for (size_t si = 0; si < shapes.size(); ++si) {
        const ShapeSpec& s = shapes[si];
        const std::string shape = std::to_string(s.k) + "x" + std::to_string(s.m);
        const Timing tg = time_variant(generic, s, static_cast<int>(si), warmup, batches, reps, false);
        const Timing tc = time_variant(cast, s, static_cast<int>(si), warmup, batches, reps, false);
        const Timing tf = time_variant(fmlal, s, static_cast<int>(si), warmup, batches, reps, false);
        if (trace_enabled) time_variant(fmlal, s, static_cast<int>(si), warmup, batches, reps, true);
        if (raw_out.is_open()) {
            for (size_t b = 0; b < tg.batch_ms.size(); ++b)
                for (size_t r = 0; r < tg.batch_ms[b].size(); ++r)
                    raw_out << shape << ",generic," << b << ',' << r << ',' << tg.batch_ms[b][r] << '\n';
            for (size_t b = 0; b < tc.batch_ms.size(); ++b)
                for (size_t r = 0; r < tc.batch_ms[b].size(); ++r)
                    raw_out << shape << ",cast," << b << ',' << r << ',' << tc.batch_ms[b][r] << '\n';
            for (size_t b = 0; b < tf.batch_ms.size(); ++b)
                for (size_t r = 0; r < tf.batch_ms[b].size(); ++r)
                    raw_out << shape << ",fmlal," << b << ',' << r << ',' << tf.batch_ms[b][r] << '\n';
            raw_out.flush();
        }

        TraceSummary ts;
        if (trace_enabled) {
            std::vector<voxcpm::DitThreadTraceSample> samples;
            voxcpm::dit_thread_trace_copy_samples(samples);
            std::vector<voxcpm::DitThreadTraceSample> own;
            own.reserve(samples.size());
            for (const auto& r : samples)
                if (r.run == static_cast<uint64_t>(si)) own.push_back(r);
            ts = summarize_trace(own, threads);
        }

        const bool selected = fmlal.graphs.empty() ? false : fmlal.graphs[si * static_cast<size_t>(n_weights)]->fmlal;
        const double weight_bytes =
            static_cast<double>(s.k) * static_cast<double>(s.m) * sizeof(ggml_fp16_t) * static_cast<double>(n_weights);
        std::fprintf(stderr,
                     "[bench] shape=%s calls/patch=%d generic p50=%.4f ms p95=%.4f rows/s=%.0f | cast p50=%.4f ms | "
                     "fmlal=%d graph p50=%.4f ms p95=%.4f rows/s=%.0f | trace wall p50=%.4f ms p95=%.4f ms "
                     "compute p50=%.4f ms p95=%.4f ms start_skew=%.4f completion_skew=%.4f ideal=%.4f idle=%.4f "
                     "calls=%llu complete=%llu "
                     "incomplete=%llu duplicate=%llu zero_row=%llu bad_time=%llu migrated=%llu unknown_cpu=%llu\n",
                     shape.c_str(), s.calls_per_patch, tg.p50, tg.p95, tg.rows_per_s, tc.p50, selected ? 1 : 0, tf.p50,
                     tf.p95, tf.rows_per_s, ts.kernel_p50_ms, ts.kernel_p95_ms, ts.compute_p50_ms, ts.compute_p95_ms,
                     ts.start_skew_p50_ms, ts.completion_skew_p50_ms, ts.ideal_p50_ms, ts.visible_idle_p50_ms,
                     static_cast<unsigned long long>(ts.calls), static_cast<unsigned long long>(ts.complete_calls),
                     static_cast<unsigned long long>(ts.incomplete_calls),
                     static_cast<unsigned long long>(ts.duplicate_thread_calls),
                     static_cast<unsigned long long>(ts.zero_row_samples),
                     static_cast<unsigned long long>(ts.bad_time_samples),
                     static_cast<unsigned long long>(ts.migrated_samples),
                     static_cast<unsigned long long>(ts.unknown_cpu_samples));
        std::fprintf(stderr, "[bench]   weight_working_set=%.1f MiB (%d x %dx%d F16) fmlal_reason=%s\n",
                     weight_bytes / (1024.0 * 1024.0), n_weights, s.k, s.m,
                     fmlal_reason(*fmlal.graphs[si * static_cast<size_t>(n_weights)]));
        std::fprintf(stderr, "[bench]   batch_p50_ms=%s batch_p95_ms=%s\n", join_values(tf.batch_p50).c_str(),
                     join_values(tf.batch_p95).c_str());
        for (const auto& kv : ts.rows_per_s_by_cpu) {
            const auto agg = ts.by_cpu.find(kv.first);
            std::fprintf(stderr, "[bench]   cpu=%d rows/s=%.0f samples=%llu rows=%.0f ns=%.0f\n", kv.first, kv.second,
                         static_cast<unsigned long long>(agg == ts.by_cpu.end() ? 0 : agg->second.samples),
                         agg == ts.by_cpu.end() ? 0.0 : agg->second.rows,
                         agg == ts.by_cpu.end() ? 0.0 : agg->second.ns);
            if (cpu_out.is_open()) {
                cpu_out << shape << ',' << kv.first << ',' << (agg == ts.by_cpu.end() ? 0 : agg->second.samples) << ','
                        << (agg == ts.by_cpu.end() ? 0.0 : agg->second.rows) << ','
                        << (agg == ts.by_cpu.end() ? 0.0 : agg->second.ns) << ',' << kv.second << '\n';
            }
        }
        // 按真实调用次数加权：FMLAL 纯内核中位数 × 每 patch 调用数。
        const double per_patch = selected ? (ts.kernel_p50_ms * s.calls_per_patch) : 0.0;
        weighted_ms_per_patch += per_patch;
        std::fprintf(stderr, "[bench]   weighted fmlal ms/patch=%.4f (calls=%d)\n", per_patch, s.calls_per_patch);
        // P0-2：该形状实际生效的行分配（加权边界或保持均分的原因）。
        const std::string split_desc = voxcpm::dit_row_split_describe(s.k, s.m);
        std::fprintf(stderr, "[bench]   split: %s\n", split_desc.c_str());

        if (csv.is_open()) {
            const std::string kw = std::to_string(s.calls_per_patch);
            const std::string nw = std::to_string(n_weights);
            const std::string wm = num(weight_bytes / (1024.0 * 1024.0));
            const std::string split_cell = "\"" + split_desc + "\"";
            write_csv_row(csv, {shape,
                                "generic",
                                "0",
                                nw,
                                kw,
                                num(tg.p50),
                                num(tg.p95),
                                num(tg.mean),
                                num(tg.rows_per_s),
                                join_values(tg.batch_p50),
                                join_values(tg.batch_p95),
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                wm,
                                ""});
            write_csv_row(csv, {shape,
                                "cast",
                                "0",
                                "1",
                                kw,
                                num(tc.p50),
                                num(tc.p95),
                                num(tc.mean),
                                num(tc.rows_per_s),
                                join_values(tc.batch_p50),
                                join_values(tc.batch_p95),
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "0",
                                ""});
            write_csv_row(csv, {shape,
                                "fmlal",
                                selected ? "1" : "0",
                                nw,
                                kw,
                                num(tf.p50),
                                num(tf.p95),
                                num(tf.mean),
                                num(tf.rows_per_s),
                                join_values(tf.batch_p50),
                                join_values(tf.batch_p95),
                                num(ts.kernel_p50_ms),
                                num(ts.kernel_p95_ms),
                                num(ts.compute_p50_ms),
                                num(ts.compute_p95_ms),
                                num(ts.start_skew_p50_ms),
                                num(ts.completion_skew_p50_ms),
                                num(ts.ideal_p50_ms),
                                num(ts.visible_idle_p50_ms),
                                num(per_patch),
                                wm,
                                split_cell});
            csv.flush();
        }
        if (cpu_out.is_open()) cpu_out.flush();
    }
    if (trace_enabled) {
        voxcpm::dit_thread_trace_write_csv();
        const auto st = voxcpm::dit_thread_trace_stats();
        std::fprintf(stderr, "[bench] trace calls=%llu active=%llu samples=%llu dropped=%llu\n",
                     static_cast<unsigned long long>(st.calls), static_cast<unsigned long long>(st.active_calls),
                     static_cast<unsigned long long>(st.samples), static_cast<unsigned long long>(st.dropped));
        voxcpm::dit_thread_trace_disable();
    }
    if (csv.is_open()) csv.close();
    if (cpu_out.is_open()) cpu_out.close();
    if (raw_out.is_open()) raw_out.close();
    {
        // 图已空闲，读取各形状的最终分配。
        std::string report = voxcpm::dit_row_split_report();
        size_t begin = 0;
        while (begin < report.size()) {
            const size_t end = report.find('\n', begin);
            std::fprintf(stderr, "[dit-split] %.*s\n", static_cast<int>(std::min(end, report.size()) - begin),
                         report.data() + begin);
            if (end == std::string::npos) break;
            begin = end + 1;
        }
    }
    std::fprintf(stderr, "[bench] TOTAL weighted fmlal ms/patch=%.4f\n", weighted_ms_per_patch);
    return 0;
}
