// =============================================================================
// test_common.h —— 快速单元测试公共框架（header-only，无第三方依赖）
//
// 约定：检查函数在 Release（NDEBUG）下仍有效，禁止标准 assert；失败时打印用例名、
// 张量名/形状/选项、期望值与实际值并继续（清单类用例需报出全部错位，不只在第一处
// 停下）；main 以 Checker::exit_code() 的非零值返回。张量用 ggml 无数据分配模式构造
// 真实形状，需要数据时再挂载调用方缓冲。
// =============================================================================

#ifndef VOXCPM_QUANT_TEST_COMMON_H
#define VOXCPM_QUANT_TEST_COMMON_H

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

#include "tensor_layout.h"
#include "voxcpm/common.h"

namespace voxcpm {
namespace testfw {

inline std::string type_name(ggml_type type) {
    const char* name = ggml_type_name(type);
    return name ? name : "UNKNOWN";
}

inline std::string join(const int64_t* values, size_t n) {
    std::string out = "[";
    for (size_t i = 0; i < n; ++i) {
        out += (i ? ", " : "") + std::to_string(values[i]);
    }
    return out + "]";
}

inline std::string layout_str(const tensor_layout::TensorLayout& layout) {
    return "nd=" + std::to_string(layout.n_dims) + " ne=" + join(layout.ne.data(), layout.ne.size());
}

inline std::string join_names(const std::vector<std::string>& names) {
    std::string out = "{";
    for (size_t i = 0; i < names.size(); ++i) {
        out += (i ? ", " : "") + names[i];
    }
    return out + "}";
}

// 逐用例记录检查数与失败数；失败打印一行上下文，超过 kMaxPrinted 条只计数
class Checker {
   public:
    explicit Checker(const char* suite)
        : suite_(suite) {}

    void begin(const std::string& case_id) {
        case_ = case_id;
    }
    // 当前被测对象描述：张量名 + 形状 + 选项，失败时随行打印
    void subject(const std::string& text) {
        subject_ = text;
    }

    bool check(bool ok, const std::string& what, const std::string& expected, const std::string& actual) {
        ++checks_;
        if (!ok) {
            ++failures_;
            if (failures_ <= kMaxPrinted) {
                std::fprintf(stderr, "[FAIL] %s | %s | %s | %s: expected=%s actual=%s\n", suite_, case_.c_str(),
                             subject_.c_str(), what.c_str(), expected.c_str(), actual.c_str());
            }
        }
        return ok;
    }

    bool truth(bool cond, const std::string& what) {
        return check(cond, what, "true", cond ? "true" : "false");
    }

    bool eq(int64_t actual, int64_t expected, const std::string& what) {
        return check(actual == expected, what, std::to_string(expected), std::to_string(actual));
    }

    bool eq(ggml_type actual, ggml_type expected, const std::string& what) {
        return check(actual == expected, what, type_name(expected), type_name(actual));
    }

    bool eq(const std::string& actual, const std::string& expected, const std::string& what) {
        return check(actual == expected, what, expected, actual);
    }

    bool eq(const tensor_layout::TensorLayout& actual, const tensor_layout::TensorLayout& expected,
            const std::string& what) {
        const bool same = actual.n_dims == expected.n_dims && actual.ne == expected.ne;
        return check(same, what, layout_str(expected), layout_str(actual));
    }

    bool eq(const std::vector<std::string>& actual, const std::vector<std::string>& expected, const std::string& what) {
        return check(actual == expected, what, join_names(expected), join_names(actual));
    }

    int checks() const {
        return checks_;
    }
    int failures() const {
        return failures_;
    }

    // 打印汇总，返回进程退出码（0 通过，1 失败）
    int exit_code() const {
        std::printf("%s: %s (%d checks, %d failures)\n", suite_, failures_ ? "FAIL" : "PASS", checks_, failures_);
        return failures_ ? 1 : 0;
    }

    static constexpr int kMaxPrinted = 50;

   private:
    const char* suite_;
    std::string case_;
    std::string subject_;
    int checks_ = 0;
    int failures_ = 0;
};

// RAII ggml 上下文（no_alloc）：只构造元信息张量，数据由调用方挂载。可移动不可拷贝
class TensorFactory {
   public:
    explicit TensorFactory(size_t max_tensors = 2048)
        : ctx_(ggml_init({max_tensors * ggml_tensor_overhead() + 1024, nullptr, true})) {}

    ~TensorFactory() {
        if (ctx_) {
            ggml_free(ctx_);
        }
    }

    TensorFactory(const TensorFactory&) = delete;
    TensorFactory& operator=(const TensorFactory&) = delete;
    TensorFactory(TensorFactory&& other) noexcept
        : ctx_(other.ctx_) {
        other.ctx_ = nullptr;
    }
    TensorFactory& operator=(TensorFactory&& other) noexcept {
        if (this != &other) {
            if (ctx_) {
                ggml_free(ctx_);
            }
            ctx_ = other.ctx_;
            other.ctx_ = nullptr;
        }
        return *this;
    }

    // 按 ggml ne 顺序给维度；长度即 n_dims，其余维补 1。无数据
    ggml_tensor* make(ggml_type type, std::initializer_list<int64_t> ne) {
        int64_t shape[GGML_MAX_DIMS] = {1, 1, 1, 1};
        int n_dims = 0;
        for (int64_t dim : ne) {
            shape[n_dims++] = dim;
        }
        return ggml_new_tensor(ctx_, type, n_dims, shape);
    }

    // 同上，维度来自数组（清单条目 / std::vector）
    ggml_tensor* make(ggml_type type, const int64_t* ne, int n_dims) {
        int64_t shape[GGML_MAX_DIMS] = {1, 1, 1, 1};
        for (int i = 0; i < n_dims && i < GGML_MAX_DIMS; ++i) {
            shape[i] = ne[i];
        }
        return ggml_new_tensor(ctx_, type, n_dims, shape);
    }

    ggml_tensor* make(ggml_type type, const std::vector<int64_t>& ne) {
        return make(type, ne.data(), static_cast<int>(ne.size()));
    }

    // 同上，并把 data 指向调用方缓冲（缓冲须至少 ggml_nbytes 字节）
    ggml_tensor* make(ggml_type type, std::initializer_list<int64_t> ne, void* data) {
        ggml_tensor* tensor = make(type, ne);
        tensor->data = data;
        return tensor;
    }

   private:
    ggml_context* ctx_ = nullptr;
};

// 输出类型直方图（测试口径：Q4_0 / Q8_0 / F16 / 其他）
struct TypeHistogram {
    int64_t q4_0 = 0;
    int64_t q8_0 = 0;
    int64_t f16 = 0;
    int64_t other = 0;

    void add(ggml_type type) {
        switch (type) {
            case GGML_TYPE_Q4_0:
                ++q4_0;
                break;
            case GGML_TYPE_Q8_0:
                ++q8_0;
                break;
            case GGML_TYPE_F16:
                ++f16;
                break;
            default:
                ++other;
                break;
        }
    }

    bool equals(int64_t n_q4, int64_t n_q8, int64_t n_f16) const {
        return q4_0 == n_q4 && q8_0 == n_q8 && f16 == n_f16 && other == 0;
    }

    std::string str() const {
        return "Q4_0=" + std::to_string(q4_0) + " Q8_0=" + std::to_string(q8_0) + " F16=" + std::to_string(f16) +
               " other=" + std::to_string(other);
    }
};

}  // namespace testfw
}  // namespace voxcpm

#endif  // VOXCPM_QUANT_TEST_COMMON_H
