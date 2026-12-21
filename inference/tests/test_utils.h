/**
 * @file test_utils.h
 * @brief 测试共用断言与诊断。Release 构建同样执行（不用 <cassert> 的 assert）。
 *
 * 约定：离散数据与复制布局逐元素精确比较（expect_vector / expect_eq）；浮点容差由
 * 各测试按算子精度预先声明并注明校准依据，禁止按失败结果倒调。失败时打印用例名、
 * 首个不一致位置的索引与两侧值，进程退出码非零。
 */

#ifndef VOXCPM_TEST_UTILS_H
#define VOXCPM_TEST_UTILS_H

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vt {

class Failure : public std::runtime_error {
   public:
    explicit Failure(const std::string& what)
        : std::runtime_error(what) {}
};

[[noreturn]] inline void fail(const std::string& message) {
    throw Failure(message);
}

inline void expect(bool ok, const std::string& what) {
    if (!ok) fail(what);
}

template <typename T, typename U>
inline void expect_eq(const T& got, const U& want, const std::string& what) {
    if (!(got == want)) {
        std::ostringstream os;
        os << what << ": got " << got << ", want " << want;
        fail(os.str());
    }
}

// 精确逐元素比较；失败时打印首个不一致的索引（1-based 由调用方在 what 中描述维度含义）。
template <typename T>
inline void expect_vector(const std::vector<T>& got, const std::vector<T>& want, const std::string& what) {
    if (got.size() != want.size()) {
        std::ostringstream os;
        os << what << ": size got " << got.size() << ", want " << want.size();
        fail(os.str());
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (!(got[i] == want[i])) {
            std::ostringstream os;
            os << what << ": index " << i << " got " << got[i] << ", want " << want[i];
            fail(os.str());
        }
    }
}

inline void expect_bit_exact(const void* got, const void* want, size_t bytes, const std::string& what) {
    const auto* a = static_cast<const unsigned char*>(got);
    const auto* b = static_cast<const unsigned char*>(want);
    for (size_t i = 0; i < bytes; ++i) {
        if (a[i] != b[i]) {
            std::ostringstream os;
            os << what << ": byte " << i << " got 0x" << std::hex << static_cast<int>(a[i]) << ", want 0x"
               << static_cast<int>(b[i]) << std::dec;
            fail(os.str());
        }
    }
}

// 浮点近似：非有限值直接失败；tol 由调用方预先声明（注释校准依据）。
inline void expect_near(float got, float want, float tol, const std::string& what) {
    if (!std::isfinite(got) || !std::isfinite(want) || std::fabs(got - want) > tol) {
        std::ostringstream os;
        os << what << ": got " << got << ", want " << want << " (tol " << tol << ")";
        fail(os.str());
    }
}

// 顺序执行命名用例；首个失败打印 FAIL 并返回 1，全部通过打印 PASS 与用例数。
inline int run(const char* suite, const std::vector<std::pair<const char*, std::function<void()>>>& cases) {
    for (const auto& [name, fn] : cases) {
        try {
            fn();
            std::fprintf(stderr, "PASS %s: %s\n", suite, name);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "FAIL %s: %s: %s\n", suite, name, error.what());
            return 1;
        }
    }
    std::fprintf(stderr, "PASS %s: %zu cases\n", suite, cases.size());
    return 0;
}

// 终止进程的错误路径（vio::die 等）：用 fork + 重新执行自身（参数 --die-case <case>）
// 核对退出码与 stderr 诊断。调用方 main 须在 argv[1] == "--die-case" 时按 argv[2]
// 分发到对应错误路径。返回 true 表示子进程以退出码 1 结束且 stderr 含 expect_text。
inline bool expect_die(const char* case_arg, const std::string& expect_text) {
    char exe[4096];
    const ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n <= 0) fail("readlink /proc/self/exe");
    exe[n] = '\0';
    std::string err_path = std::string("/tmp/voxcpm-test-die-") + std::to_string(::getpid()) + ".txt";
    const pid_t pid = ::fork();
    if (pid < 0) fail("fork");
    if (pid == 0) {
        const int fd = ::open(err_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        ::dup2(fd, 2);
        ::close(fd);
        ::execl(exe, exe, "--die-case", case_arg, static_cast<char*>(nullptr));
        ::_exit(127);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    std::string text;
    {
        std::ifstream in(err_path);
        text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    ::unlink(err_path.c_str());
    const bool exited = WIFEXITED(status) != 0 && WEXITSTATUS(status) == 1;
    const bool found = text.find(expect_text) != std::string::npos;
    if (!exited || !found)
        std::fprintf(stderr, "  [die-case %s] exit=%d matched=%d\nstderr:\n%s\n", case_arg, status, found ? 1 : 0,
                     text.c_str());
    return exited && found;
}

}  // namespace vt

#endif  // VOXCPM_TEST_UTILS_H
