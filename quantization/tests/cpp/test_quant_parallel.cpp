// =============================================================================
// test_quant_parallel —— 按行并行量化的分块与写入一致性
//
// quantize_rows_parallel 每块行数 max(1, 65536 / 行宽)。以单次完整的
// ggml_quantize_chunk 为参考，1/2/4/8 线程各重复 3 次：输出大小须等于
// ggml_row_size × 行数，且完整字节与参考一致；数据让相邻行可区分，失败时报告首个
// 不同的行与字节偏移。本项只验证分块与写入，数值误差另测。
// =============================================================================

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "quant_kernel.h"
#include "test_common.h"

namespace {

using voxcpm::testfw::Checker;

struct Shape {
    int64_t n_per_row;
    int64_t n_rows;
    const char* note;  // 覆盖点
};

// 相邻行可区分：行号与列号都进入数值
std::vector<float> make_rows(int64_t n_per_row, int64_t n_rows) {
    std::vector<float> src(static_cast<size_t>(n_per_row * n_rows));
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t i = 0; i < n_per_row; ++i) {
            const uint32_t h = static_cast<uint32_t>(r) * 2654435761u + static_cast<uint32_t>(i) * 40503u;
            src[static_cast<size_t>(r * n_per_row + i)] = (static_cast<int>(h % 2001) - 1000) / 1000.0f;
        }
    }
    return src;
}

}  // namespace

int main() {
    Checker c("quant-parallel");
    const std::vector<Shape> shapes = {
        {32, 1, "最小合法块、线程多于任务"},
        {1024, 1, "单行"},
        {1024, 63, "首个分块边界内"},
        {1024, 64, "恰好一块（65536/1024=64）"},
        {1024, 65, "一块 + 尾行"},
        {1024, 128, "整两块"},
        {1024, 129, "多块尾行"},
        {1024, 513, "超过 8 个任务"},
        {65568, 3, "每块最少一行（65536/65568=0 → 1）"},
    };
    // 分块公式自检：行宽 → 每块行数
    c.begin("CHUNK");
    c.subject("rows_per_chunk = max(1, 65536 / 行宽)");
    c.eq(std::max<int64_t>(1, (64 * 1024) / 1024), 64, "行宽 1024 → 每块 64 行");
    c.eq(std::max<int64_t>(1, (64 * 1024) / 65568), 1, "行宽 65568 → 每块 1 行");
    c.eq(std::max<int64_t>(1, (64 * 1024) / 32), 2048, "行宽 32 → 每块 2048 行");

    for (const ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        for (const Shape& s : shapes) {
            c.begin("PAR");
            const std::string label = std::string(ggml_type_name(type)) + " row=" + std::to_string(s.n_per_row) +
                                      " rows=" + std::to_string(s.n_rows) + "（" + s.note + "）";
            c.subject(label);
            const std::vector<float> src = make_rows(s.n_per_row, s.n_rows);
            const size_t row_size = ggml_row_size(type, s.n_per_row);
            const size_t total = row_size * static_cast<size_t>(s.n_rows);

            // 参考：单次完整 ggml_quantize_chunk
            std::vector<uint8_t> ref(total);
            const size_t written = ggml_quantize_chunk(type, src.data(), ref.data(), 0, s.n_rows, s.n_per_row, nullptr);
            c.eq(written, total, "参考写入字节数");

            for (const int threads : {1, 2, 4, 8}) {
                for (int rep = 0; rep < 3; ++rep) {
                    std::vector<uint8_t> out;
                    const bool ok =
                        voxcpm::quant_kernel::quantize_rows_parallel(type, src, s.n_rows, s.n_per_row, threads, &out);
                    c.subject(label + " threads=" + std::to_string(threads) + " rep=" + std::to_string(rep));
                    c.truth(ok, "quantize_rows_parallel 返回 true");
                    c.eq(out.size(), total, "输出大小 = ggml_row_size × 行数");
                    if (out.size() != ref.size()) {
                        continue;
                    }
                    size_t diff = 0;
                    while (diff < total && out[diff] == ref[diff]) {
                        ++diff;
                    }
                    c.check(diff == total, "与单次参考逐字节一致", "无差异",
                            diff == total ? "无差异"
                                          : "首个差异行 " + std::to_string(diff / row_size) + " 字节偏移 " +
                                                std::to_string(diff % row_size) + "（块内）");
                }
            }
        }
    }

    // ---- 参数拒绝 ----
    c.begin("REJECT");
    {
        std::vector<float> src(64, 1.0f);
        std::vector<uint8_t> out;
        c.subject("n_per_row=0");
        c.truth(!voxcpm::quant_kernel::quantize_rows_parallel(GGML_TYPE_Q8_0, src, 1, 0, 1, &out), "行宽 0 返回 false");
        c.subject("n_rows<0");
        c.truth(!voxcpm::quant_kernel::quantize_rows_parallel(GGML_TYPE_Q8_0, src, -1, 32, 1, &out),
                "负行数返回 false");
        c.subject("F16 目标");
        c.truth(!voxcpm::quant_kernel::quantize_rows_parallel(GGML_TYPE_F16, src, 1, 64, 1, &out),
                "非量化类型返回 false");
    }

    return c.exit_code();
}
