// it14 gemm4v 位一致测试（设备端运行）：融合 kernel vs gemm(4)+gemv 拆分路径。
// 自包含：内联量化 + 按 [k*32 + j*8 + i] 布局直接构造 4x8 交错权重缓冲。
// 只链接 arch/arm/repack.cpp（真实 I8MM kernel）。全部 PASS 输出 "ALL PASS"。
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "ggml.h"

typedef uint16_t ggml_half;

// ---- kernel 签名（repack.h 内 extern "C"） ----
extern "C" {
void ggml_gemm_q4_0_4x8_q8_0(int n, float* s, size_t bs, const void* vx, const void* vy, int nr, int nc);
void ggml_gemv_q4_0_4x8_q8_0(int n, float* s, size_t bs, const void* vx, const void* vy, int nr, int nc);
void ggml_gemm4v_q4_0_4x8_q8_0(int n, float* s, size_t bs, const void* vx, const void* vy, int nr, int nc);
void ggml_gemm_q8_0_4x8_q8_0(int n, float* s, size_t bs, const void* vx, const void* vy, int nr, int nc);
void ggml_gemv_q8_0_4x8_q8_0(int n, float* s, size_t bs, const void* vx, const void* vy, int nr, int nc);
void ggml_gemm4v_q8_0_4x8_q8_0(int n, float* s, size_t bs, const void* vx, const void* vy, int nr, int nc);
}

// ---- 链接桩：arm repack TU 死代码/工具引用 ----
extern "C" {
size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    return (size_t)(ne / 32) * (type == GGML_TYPE_Q8_0 ? 34 : 18);
}
void ggml_gemm_q4_0_8x8_q8_0_generic(int, float*, size_t, const void*, const void*, int, int) {}
void ggml_gemv_q4_0_8x8_q8_0_generic(int, float*, size_t, const void*, const void*, int, int) {}
void __assert2(const char*, int, const char*, const char*) {}
}

// ---- fp16（自实现，避免链 ggml.c） ----
static ggml_half fp32_to_fp16(float f) {
    const int e = 127 + 15;
    union {
        float f;
        uint32_t u;
    } u;
    u.f = f;
    const int sign = (u.u >> 16) & 0x8000;
    int exp = (int)((u.u >> 23) & 0xff) - e;
    int man = u.u & 0x7fffff;
    if (exp <= -25) {
        return (ggml_half)sign;
    }
    if (exp >= 16) {
        return (ggml_half)(sign | 0x7bff);
    }
    if (exp <= 0) {
        man |= 0x800000;
        const int shift = 1 - exp;
        man += (1 << (shift - 1));
        man >>= shift;
        return (ggml_half)(sign | (man >> 13));
    }
    man += 0x1000;
    if (man & 0x800000) {
        exp += 1;
        man = 0;
    }
    return (ggml_half)(sign | (exp << 10) | (man >> 13));
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static float frnd(float lo, float hi) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    const float u = (float)((rng_state >> 40) & 0xffffff) / (float)0xffffff;
    return lo + (hi - lo) * u;
}

static void quant_q4_0(const float* x, uint8_t* qs, ggml_half* d) {
    float m = 0;
    for (int i = 0; i < 32; i++) {
        const float a = fabsf(x[i]);
        if (a > m) {
            m = a;
        }
    }
    const float dd = m / 8.0f;
    const float id = dd ? 1.0f / dd : 0.0f;
    *d = fp32_to_fp16(dd);
    for (int i = 0; i < 16; i++) {
        const int v0 = (int)lrintf(x[2 * i] * id) & 0x0f;
        const int v1 = (int)lrintf(x[2 * i + 1] * id) & 0x0f;
        qs[i] = (uint8_t)(v0 | (v1 << 4));
    }
}

static void quant_q8_0(const float* x, int8_t* qs, ggml_half* d) {
    float m = 0;
    for (int i = 0; i < 32; i++) {
        const float a = fabsf(x[i]);
        if (a > m) {
            m = a;
        }
    }
    const float dd = m / 127.0f;
    const float id = dd ? 1.0f / dd : 0.0f;
    *d = fp32_to_fp16(dd);
    for (int i = 0; i < 32; i++) {
        qs[i] = (int8_t)lrintf(x[i] * id);
    }
}

static bool check_type(bool is_q4, int nr) {
    const int K = 512;
    const int NC = 48;
    const int nb = K / 32;
    const int qs_per_blk_row = is_q4 ? 16 : 32;  // 单行单块 quant 字节
    const int blk4 = is_q4 ? 72 : 136;           // 交错块字节（d[4] + qs）

    // ---- 权重块量化 + 按 [k*32 + j*8 + i] 构造交错缓冲 ----
    std::vector<float> wf((size_t)NC * K);
    for (auto& v : wf) {
        v = frnd(-3.0f, 3.0f);
    }
    std::vector<uint8_t> wrep((size_t)(NC / 4) * nb * blk4, 0);
    for (int g = 0; g < NC / 4; g++) {
        for (int l = 0; l < nb; l++) {
            uint8_t* dst = wrep.data() + ((size_t)g * nb + l) * blk4;
            ggml_half dvals[4];
            uint8_t rows[4][32];
            for (int j = 0; j < 4; j++) {
                const float* x = wf.data() + ((size_t)(g * 4 + j) * K) + (size_t)l * 32;
                if (is_q4) {
                    quant_q4_0(x, rows[j], &dvals[j]);
                } else {
                    quant_q8_0(x, (int8_t*)rows[j], &dvals[j]);
                }
            }
            memcpy(dst, dvals, 8);
            const int nq = qs_per_blk_row / 8;  // k-chunk 数（q4:2, q8:4）
            for (int k = 0; k < nq; k++) {
                for (int j = 0; j < 4; j++) {
                    for (int i = 0; i < 8; i++) {
                        dst[8 + k * 32 + j * 8 + i] = rows[j][k * 8 + i];
                    }
                }
            }
        }
    }

    // ---- 激活：rows 0-3 交错 q8_0x4，rows 4.. 逐行 q8_0（同 forward_mul_mat） ----
    std::vector<float> af((size_t)nr * K);
    for (auto& v : af) {
        v = frnd(-4.0f, 4.0f);
    }
    std::vector<uint8_t> aq((size_t)nr * 34 * nb);
    {
        ggml_half dvals[4];
        uint8_t rows[4][32];
        for (int l = 0; l < nb; l++) {
            uint8_t* dst = aq.data() + (size_t)l * 136;
            for (int m = 0; m < 4; m++) {
                quant_q8_0(af.data() + (size_t)m * K + (size_t)l * 32, (int8_t*)rows[m], &dvals[m]);
            }
            memcpy(dst, dvals, 8);
            for (int k = 0; k < 4; k++) {
                for (int m = 0; m < 4; m++) {
                    for (int i = 0; i < 8; i++) {
                        dst[8 + k * 32 + m * 8 + i] = rows[m][k * 8 + i];
                    }
                }
            }
        }
        for (int r = 4; r < nr; r++) {
            for (int l = 0; l < nb; l++) {
                uint8_t* dst = aq.data() + ((size_t)r * nb + l) * 34;
                quant_q8_0(af.data() + (size_t)r * K + (size_t)l * 32, (int8_t*)(dst + 2), (ggml_half*)dst);
            }
        }
    }

    const size_t bs = NC + 8;  // 行内步长（floats），故意含非 16 对齐余量
    std::vector<float> ref((size_t)nr * bs, 0.0f), tst((size_t)nr * bs, 0.0f);

    if (is_q4) {
        ggml_gemm_q4_0_4x8_q8_0(K, ref.data(), bs, wrep.data(), aq.data(), 4, NC);
        for (int r = 4; r < nr; r++) {
            ggml_gemv_q4_0_4x8_q8_0(K, ref.data() + r * bs, bs, wrep.data(), aq.data() + (size_t)r * nb * 34, 1, NC);
        }
        ggml_gemm4v_q4_0_4x8_q8_0(K, tst.data(), bs, wrep.data(), aq.data(), nr, NC);
    } else {
        ggml_gemm_q8_0_4x8_q8_0(K, ref.data(), bs, wrep.data(), aq.data(), 4, NC);
        for (int r = 4; r < nr; r++) {
            ggml_gemv_q8_0_4x8_q8_0(K, ref.data() + r * bs, bs, wrep.data(), aq.data() + (size_t)r * nb * 34, 1, NC);
        }
        ggml_gemm4v_q8_0_4x8_q8_0(K, tst.data(), bs, wrep.data(), aq.data(), nr, NC);
    }

    const bool ok = memcmp(ref.data(), tst.data(), ref.size() * sizeof(float)) == 0;
    float mx = 0;
    size_t bad_i = (size_t)-1;
    uint32_t bad_r = 0, bad_t = 0;
    union {
        float f;
        uint32_t u;
    } cvt;
    for (size_t i = 0; i < ref.size(); i++) {
        const float dd = fabsf(ref[i] - tst[i]);
        if (dd > mx) {
            mx = dd;
        }
        if (memcmp(&ref[i], &tst[i], 4) != 0 && bad_i == (size_t)-1) {
            bad_i = i;
            memcpy(&cvt.f, &ref[i], 4);
            bad_r = cvt.u;
            memcpy(&cvt.f, &tst[i], 4);
            bad_t = cvt.u;
        }
    }
    if (bad_i != (size_t)-1) {
        std::printf("    first bit-diff @idx %zu (row %zu col %zu): ref=0x%08x tst=0x%08x\n", bad_i, bad_i / bs,
                    bad_i % bs, bad_r, bad_t);
    }
    std::printf("  nr=%d %s: %s (maxdiff=%.6g)\n", nr, is_q4 ? "q4_0_4x8" : "q8_0_4x8", ok ? "BIT-EXACT" : "MISMATCH",
                mx);
    return ok;
}

// 两条路径共用余行加载逻辑，互相比对不能发现相同的错读。
// 每列权重只选中一个 8 字节段的首元素，所有 scale 均为 FP16 的 1。
static bool check_q8_tail_chunks() {
    alignas(16) uint8_t w[136] = {};
    alignas(16) uint8_t a[136 + 34] = {};
    const ggml_half one = 0x3c00;
    memcpy(a + 136, &one, sizeof(one));
    for (int i = 0; i < 4; ++i) {
        memcpy(w + 2 * i, &one, sizeof(one));
        w[8 + 32 * i + 8 * i] = 1;
        a[136 + 2 + 8 * i] = i + 1;
    }
    float single[4] = {}, fused[5][4] = {};
    ggml_gemv_q8_0_4x8_q8_0(32, single, 4, w, a + 136, 1, 4);
    ggml_gemm4v_q8_0_4x8_q8_0(32, fused[0], 4, w, a, 5, 4);
    for (int i = 0; i < 4; ++i) {
        if (single[i] != i + 1 || fused[4][i] != i + 1) {
            std::printf("Q8 chunk %d: expected %d, gemv=%g gemm4v=%g\n", i, i + 1, single[i], fused[4][i]);
            return false;
        }
    }
    return true;
}

int main() {
    bool all = check_q8_tail_chunks();
    for (int trial = 0; trial < 8 && all; trial++) {
        for (int nr = 5; nr <= 7; nr++) {
            all &= check_type(true, nr);
            all &= check_type(false, nr);
        }
    }
    std::printf("%s\n", all ? "ALL PASS" : "FAILED");
    return all ? 0 : 1;
}
