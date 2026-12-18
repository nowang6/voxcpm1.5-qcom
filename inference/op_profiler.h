/**
 * @file op_profiler.h
 * @brief 逐算子计时画像（VOXCPM_PROFILE_OPS=1 时启用，工具共享）
 *
 * 从 vae_decode_mock.cpp 的 OpProfiler 提取（该工具保留原实现未动，此头供
 * 新工具复用）。两种用法：
 *  1. 单 CPU backend 临时 sched（ProfileSched::attach）——离线图画像；
 *  2. 经 VoxCPMBackend::set_eval_callback 挂到生产路径的单 backend sched
 *     （VOXCPM_PROFILE_OPS=1）。
 *
 * 计时语义：sched 在节点计算完成后回调 ask=false，(now - last) 覆盖"上一回调
 * 以来"的耗时，归属给当前节点 t（含其 synchronize）。**注意**：callback 路径
 * 强制逐节点 graph_view 计算，每节点含一次后端提交/同步开销，逐 op 绝对耗时
 * 相对生产路径显著膨胀——本画像用于节点清单/形状/占比参考，不可当作生产
 * per-op 成本。
 *
 * 聚合键包含阶段、算子、实现标识、权重名、输入/输出类型与形状、权重 buffer
 * 类型。实现标识无法从张量确认时记为 unknown，不按权重类型推断内核。
 */

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

struct OpProfiler {
    struct Agg {
        double us = 0.0;
        int64_t count = 0;
    };

    // 聚合键以 '\t' 分隔：stage / op / impl / weight / src0 / src1 / dst / weight_buft
    std::map<std::string, Agg> by_key;
    // 跨阶段按 backend buffer 汇总
    std::map<std::string, double> us_by_buft;
    std::map<std::string, Agg> by_stage;
    const ggml_tensor* prev = nullptr;
    std::chrono::steady_clock::time_point last{};
    double total_us = 0.0;  // 不逐节点截断，避免百分比分母偏小
    int64_t n_nodes = 0;    // 回调看到的节点总数
    int64_t n_dropped = 0;  // 无法归属/计时异常而丢弃的条数
    int64_t n_calls = 0;    // begin_call/end_call 次数
    std::string stage = "(unknown)";
    std::string csv_path;  // 非空时在 dump_top（或每轮 flush）写出 CSV

    static std::string shape_of(const ggml_tensor* t) {
        if (t == nullptr) return "-";
        std::ostringstream oss;
        oss << ggml_type_name(t->type) << "[";
        for (int i = 0; i < 4; ++i) {
            if (i > 0) oss << ",";
            oss << t->ne[i];
        }
        oss << "]";
        return oss.str();
    }

    // 实现标识只记录能从张量直接确认的信息：
    //  - GGML_OP_CUSTOM：使用节点名（dit_mul_mat 会写入 dit_fmlal_f16x5）；
    //  - GGML_OP_MUL_MAT：ggml 内部按类型/buffer 派发具体内核，张量层不可见，
    //    记为 unknown，不能凭权重类型推断；
    //  - 其他：使用 op desc。
    static std::string impl_of(const ggml_tensor* t) {
        if (t == nullptr) return "unknown";
        if (t->op == GGML_OP_CUSTOM) {
            return t->name[0] != '\0' ? std::string("custom:") + t->name : std::string("custom:unknown");
        }
        if (t->op == GGML_OP_MUL_MAT) return "unknown";
        const char* d = ggml_op_desc(t);
        return d ? d : "unknown";
    }

    // 名字也可能来自已命名的激活。仅识别持久权重缓冲区中的输入。
    static const ggml_tensor* weight_of(const ggml_tensor* t) {
        const auto* w = t ? t->src[0] : nullptr;
        return w && w->buffer && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS
                   ? w
                   : nullptr;
    }

    static std::string weight_name_of(const ggml_tensor* t) {
        const auto* w = weight_of(t);
        return w ? w->name : "";
    }

    static std::string weight_buft_of(const ggml_tensor* t) {
        const auto* w = weight_of(t);
        if (!w) return "";
        const char* n = ggml_backend_buffer_name(w->buffer);
        return n ? n : "?";
    }

    static std::string key_of(const ggml_tensor* t, const std::string& stage_name) {
        std::ostringstream oss;
        oss << stage_name << '\t' << ggml_op_desc(t) << '\t' << impl_of(t) << '\t' << weight_name_of(t) << '\t'
            << shape_of(t->src[0]) << '\t' << shape_of(t->src[1]) << '\t' << shape_of(t) << '\t' << weight_buft_of(t);
        return oss.str();
    }

    static const char* buft_of(const ggml_tensor* t) {
        if (t == nullptr || t->buffer == nullptr) return "?";
        const char* n = ggml_backend_buffer_name(t->buffer);
        return n ? n : "?";
    }

    void account(const ggml_tensor* t, double us) {
        ++n_nodes;
        if (t == nullptr || !(us >= 0.0)) {
            ++n_dropped;
            return;
        }
        const std::string key = key_of(t, stage);
        Agg& agg = by_key[key];
        agg.us += us;
        agg.count += 1;
        Agg& stag = by_stage[stage];
        stag.us += us;
        stag.count += 1;
        total_us += us;
        us_by_buft[buft_of(t)] += us;
    }

    // ggml_backend_sched_eval_callback 签名
    static bool callback(ggml_tensor* t, bool ask, void* user_data) {
        auto* self = static_cast<OpProfiler*>(user_data);
        if (ask) {
            // ask=true 在节点提交前触发：以此作为该节点计时起点。结束回调
            // 先取时间戳再做字符串/聚合工作，避免把 account() 的开销计入
            // 下一节点（审查意见 #7）。
            self->last = std::chrono::steady_clock::now();
            return true;  // 观测全部节点
        }
        const auto now = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(now - self->last).count();
        // (now-last) = 当前节点 t 自身的计算 + synchronize，归属给 t。
        // 修复 2026-09-20 前的 off-by-one：曾归属给前驱 prev，导致画像中
        // 每个节点的时间被挪到其后继桶上（如 o_proj GEMM 记到
        // "RESHAPE src0=FLASH_ATTN_EXT" 桶），占比整体错位一格。
        self->account(t, us);
        return true;
    }

    void begin_call(const char* stage_name = nullptr) {
        ++n_calls;
        stage = (stage_name != nullptr && stage_name[0] != '\0') ? stage_name : "(unknown)";
        prev = nullptr;
        last = std::chrono::steady_clock::now();
    }

    void end_call() {
        // 可选：每轮结束后批量重写 CSV。默认只在 dump_top 写一次，避免画像
        // 期间的文件 I/O 进一步扰动；VOXCPM_PROFILE_OPS_CSV_FLUSH=1 打开逐轮。
        const char* flush = std::getenv("VOXCPM_PROFILE_OPS_CSV_FLUSH");
        if (flush != nullptr && flush[0] == '1' && !csv_path.empty()) write_csv();
    }

    static std::string csv_escape(const std::string& s) {
        if (s.find_first_of(",\"\n\r") == std::string::npos) return s;
        std::string out;
        out.reserve(s.size() + 2);
        out.push_back('"');
        for (char c : s) {
            if (c == '"') out.push_back('"');
            out.push_back(c);
        }
        out.push_back('"');
        return out;
    }

    static std::vector<std::string> split_key(const std::string& key) {
        std::vector<std::string> fields;
        fields.reserve(8);
        size_t begin = 0;
        while (true) {
            const size_t tab = key.find('\t', begin);
            if (tab == std::string::npos) {
                fields.push_back(key.substr(begin));
                break;
            }
            fields.push_back(key.substr(begin, tab - begin));
            begin = tab + 1;
        }
        while (fields.size() < 8) fields.emplace_back();
        return fields;
    }

    void write_csv() const {
        if (csv_path.empty()) return;
        std::ofstream out(csv_path, std::ios::trunc);
        if (!out) {
            std::cerr << "[profile] 无法写出 CSV: " << csv_path << "\n";
            return;
        }
        out << "stage,op,impl,weight,src0,src1,dst,weight_buft,calls,total_ms,avg_us,pct\n";
        std::vector<std::pair<std::string, Agg>> items(by_key.begin(), by_key.end());
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.second.us > b.second.us; });
        for (const auto& item : items) {
            const auto f = split_key(item.first);
            const double total_ms = item.second.us / 1000.0;
            const double avg_us = item.second.count > 0 ? item.second.us / static_cast<double>(item.second.count) : 0.0;
            const double pct = total_us > 0 ? 100.0 * item.second.us / static_cast<double>(total_us) : 0.0;
            out << csv_escape(f[0]) << ',' << csv_escape(f[1]) << ',' << csv_escape(f[2]) << ',' << csv_escape(f[3])
                << ',' << csv_escape(f[4]) << ',' << csv_escape(f[5]) << ',' << csv_escape(f[6]) << ','
                << csv_escape(f[7]) << ',' << item.second.count << ',' << std::fixed << std::setprecision(3) << total_ms
                << ',' << std::setprecision(2) << avg_us << ',' << std::setprecision(2) << pct << '\n';
        }
        out.flush();
    }

    void dump_top(int top_n, int n_calls) const {
        std::cerr << "\n[profile] by backend (n_calls=" << n_calls << ")\n";
        for (const auto& kv : us_by_buft) {
            std::cerr << "  " << std::fixed << std::setprecision(1) << kv.second / 1000.0 << " ms | " << kv.first
                      << "\n";
        }
        std::cerr << "[profile] nodes=" << n_nodes << " dropped=" << n_dropped << " calls=" << this->n_calls << "\n";
        std::cerr << "[profile] by stage\n";
        for (const auto& kv : by_stage) {
            std::cerr << "  " << std::fixed << std::setprecision(1) << std::setw(10) << kv.second.us / 1000.0
                      << " ms | " << std::setw(8) << kv.second.count << " nodes | " << kv.first << "\n";
        }
        std::vector<std::pair<std::string, Agg>> items(by_key.begin(), by_key.end());
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.second.us > b.second.us; });
        std::cerr << "[profile] top " << std::min<size_t>(top_n, items.size()) << " ops by total time (" << n_calls
                  << " calls, total " << std::fixed << std::setprecision(1) << static_cast<double>(total_us) / 1000.0
                  << " ms)\n";
        std::cerr << std::string(96, '-') << "\n";
        double cumulative = 0.0;
        for (size_t i = 0; i < items.size() && i < static_cast<size_t>(top_n); ++i) {
            cumulative += items[i].second.us;
            const int64_t n = items[i].second.count;
            std::string key = items[i].first;
            for (char& c : key) {
                if (c == '\t') c = '|';
            }
            std::cerr << std::fixed << std::setprecision(1) << std::setw(10) << items[i].second.us / 1000.0 << " ms | "
                      << std::setw(7) << n << "x | " << std::setprecision(2) << std::setw(5)
                      << (total_us > 0 ? 100.0 * items[i].second.us / total_us : 0.0) << "% | cum "
                      << std::setprecision(1) << std::setw(5) << (total_us > 0 ? 100.0 * cumulative / total_us : 0.0)
                      << "% | " << key << "\n";
        }
        write_csv();
    }
};

// 画像用单 backend sched（工具侧自建；生产路径经 VoxCPMBackend::set_eval_callback）
struct ProfileSched {
    ggml_backend_sched_t sched = nullptr;
    OpProfiler profiler;

    void attach(ggml_backend_t backend) {
        if (sched != nullptr) return;
        ggml_backend_t backends[1] = {backend};
        sched = ggml_backend_sched_new(backends, nullptr, 1, 8192,
                                       /*parallel=*/false, /*op_offload=*/false);
        ggml_backend_sched_set_eval_callback(sched, OpProfiler::callback, &profiler);
    }
};
