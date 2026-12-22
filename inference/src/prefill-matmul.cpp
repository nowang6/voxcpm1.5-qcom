#include "prefill-matmul.h"
#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_FP16_FML)
#include <asm/hwcap.h>
#include <sys/auxv.h>

#include <algorithm>

#include "fmlal-tile.h"
namespace voxcpm {
static void prefill_f16(ggml_tensor* dst, int ith, int nth, void*) {
    const auto* w = static_cast<const ggml_fp16_t*>(dst->src[0]->data);
    const auto* x = static_cast<const ggml_fp16_t*>(dst->src[1]->data);
    auto* y = static_cast<float*>(dst->data);
    const int k = dst->src[0]->ne[0], m = dst->ne[0], n = dst->ne[1];
    constexpr int width = 4;
    const int tasks = ((n + width - 1) / width) * m;
    for (int i = tasks * ith / nth; i < tasks * (ith + 1) / nth; ++i) {
        int col = i / m * width, row = i % m;
        auto* a = x + col * k;
        auto* b = y + col * m;
        switch (std::min(width, n - col)) {
            case 1:
                tile<1>(w, a, b, row, k, m);
                break;
            case 2:
                tile<2>(w, a, b, row, k, m);
                break;
            case 3:
                tile<3>(w, a, b, row, k, m);
                break;
            case 4:
                tile<4>(w, a, b, row, k, m);
                break;
        }
    }
}
}  // namespace voxcpm
#endif
namespace voxcpm {
ggml_tensor* PrefillMatmul::project(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x) {
#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_FP16_FML)
    const auto k = w->ne[0], m = w->ne[1];
    const int shape = k == 1024 ? (m == 4096 ? 0 : m == 1024 ? 1 : m == 128 ? 2 : -1) : k == 4096 && m == 1024 ? 3 : -1;
    if (enabled && shape >= 0 && (getauxval(AT_HWCAP) & HWCAP_ASIMDFHM) && w->type == GGML_TYPE_F16 &&
        x->type == GGML_TYPE_F32 && x->ne[0] == k && ggml_is_matrix(w) && ggml_is_matrix(x) && ggml_is_contiguous(w) &&
        ggml_is_contiguous(x)) {
        if (last != x) {
            last = x;
            half = ggml_cast(ctx, x, GGML_TYPE_F16);
            ++casts;
        }
        ++hits[shape];
        ggml_tensor* args[] = {w, half};
        return ggml_set_name(
            ggml_custom_4d(ctx, GGML_TYPE_F32, m, x->ne[1], 1, 1, args, 2, prefill_f16, GGML_N_TASKS_MAX, nullptr),
            "prefill_fmlal");
    }
#endif
    return ggml_mul_mat(ctx, w, x);
}
}  // namespace voxcpm
