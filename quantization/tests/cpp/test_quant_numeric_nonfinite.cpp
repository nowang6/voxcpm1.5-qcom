#include <limits>
#include <vector>

#include "quant_kernel.h"
#include "test_common.h"

int main() {
    voxcpm::testfw::Checker c("quant-numeric-nonfinite");
    const float inf = std::numeric_limits<float>::infinity();
    for (const auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (float bad : {inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
            c.begin("NONFINITE");
            c.subject(std::string(ggml_type_name(type)) + " value=" + std::to_string(bad));
            std::vector<float> src(65 * 1024, 1.0f);
            src.back() = bad;
            std::vector<uint8_t> out;
            c.truth(!voxcpm::quant_kernel::quantize_rows_parallel(type, src, 65, 1024, 4, &out),
                    "尾块含非有限值应拒绝");
            c.truth(out.empty(), "检查应先于输出写入");
        }
    }
    return c.exit_code();
}
