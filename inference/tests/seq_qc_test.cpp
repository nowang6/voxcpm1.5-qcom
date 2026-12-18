#include <cstdio>

#include "voxcpm/seq-qc.h"

namespace {

struct TargetCase {
    ggml_type src;
    bool prefer_q4;
    ggml_type expected;
};

}  // namespace

int main() {
    const TargetCase cases[] = {
        {GGML_TYPE_Q4_0, true, GGML_TYPE_Q4_0}, {GGML_TYPE_Q4_0, false, GGML_TYPE_Q4_0},
        {GGML_TYPE_Q8_0, true, GGML_TYPE_Q4_0}, {GGML_TYPE_Q8_0, false, GGML_TYPE_Q8_0},
        {GGML_TYPE_F16, true, GGML_TYPE_Q4_0},  {GGML_TYPE_F16, false, GGML_TYPE_Q8_0},
    };
    for (const auto& c : cases) {
        const ggml_type actual = voxcpm::seq_qc_target_type_for_source(c.src, c.prefer_q4);
        if (actual != c.expected) {
            std::fprintf(stderr, "FAIL: src=%s prefer_q4=%d: got %s, expected %s\n", ggml_type_name(c.src), c.prefer_q4,
                         ggml_type_name(actual), ggml_type_name(c.expected));
            return 1;
        }
    }
    std::printf("seq-qc target type: 6 cases PASS\n");
    return 0;
}
