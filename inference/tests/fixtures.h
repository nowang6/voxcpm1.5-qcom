/**
 * @file fixtures.h
 * @brief 测试夹具：临时目录、最小 NPY/NPZ 写出、最小 GGUF 写出
 *
 * 不依赖外部资产：npz 用于 io_utils 与 prompt_layout 测试，GGUF 用于 tokenizer /
 * weight-store / base-lm / DiT 的小模型。全部数据在进程内生成，文件落在临时目录，
 * 析构时整目录删除（可重复创建与清理）。
 */

#ifndef VOXCPM_TEST_FIXTURES_H
#define VOXCPM_TEST_FIXTURES_H

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "ggml.h"
#include "gguf.h"

namespace vt {

// =============================================================================
// 临时目录
// =============================================================================

class TempDir {
   public:
    explicit TempDir(const std::string& prefix = "voxcpm-test-") {
        std::filesystem::path base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            std::filesystem::path candidate =
                base / (prefix + std::to_string(::getpid()) + "-" + std::to_string(attempt));
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec)) {
                dir_ = candidate;
                return;
            }
        }
        throw std::runtime_error("cannot create temp directory under " + base.string());
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    std::string path(const std::string& name) const {
        return (dir_ / name).string();
    }

   private:
    std::filesystem::path dir_;
};

// =============================================================================
// NPY v1.0 / NPZ（仅 STORED zip 条目，与 io_utils 读取口径一致）
// =============================================================================

// 构造 npy 字节：descr 形如 "<f4"；data 为按 shape 与存储顺序排好的原始字节。
std::vector<uint8_t> npy_bytes(const std::string& descr, bool fortran, const std::vector<int64_t>& shape,
                               const std::vector<uint8_t>& data) {
    std::string dict = "{'descr': '" + descr + "', 'fortran_order': " + (fortran ? "True" : "False") + ", 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) dict += (i ? ", " : "") + std::to_string(shape[i]);
    dict += "), }";
    // 魔数(6) + 版本(2) + 头长(2) + 头：总长补空格到 64 的倍数，再以换行结尾
    size_t header_len = dict.size() + 1;
    const size_t total = 10 + header_len;
    header_len += (64 - total % 64) % 64;
    std::string header(dict);
    header.append(header_len - dict.size() - 1, ' ');
    header.push_back('\n');

    std::vector<uint8_t> out;
    out.insert(out.end(), {0x93, 'N', 'U', 'M', 'P', 'Y', 0x01, 0x00});
    out.push_back(static_cast<uint8_t>(header_len & 0xff));
    out.push_back(static_cast<uint8_t>(header_len >> 8));
    out.insert(out.end(), header.begin(), header.end());
    out.insert(out.end(), data.begin(), data.end());
    return out;
}

template <typename T>
std::vector<uint8_t> raw_bytes(const std::vector<T>& values) {
    std::vector<uint8_t> out(values.size() * sizeof(T));
    std::memcpy(out.data(), values.data(), out.size());
    return out;
}

inline std::vector<uint8_t> npy_f32(const std::vector<int64_t>& shape, bool fortran, const std::vector<float>& data) {
    return npy_bytes("<f4", fortran, shape, raw_bytes(data));
}

inline std::vector<uint8_t> npy_f64(const std::vector<int64_t>& shape, bool fortran, const std::vector<double>& data) {
    return npy_bytes("<f8", fortran, shape, raw_bytes(data));
}

inline std::vector<uint8_t> npy_i32(const std::vector<int64_t>& shape, bool fortran, const std::vector<int32_t>& data) {
    return npy_bytes("<i4", fortran, shape, raw_bytes(data));
}

inline std::vector<uint8_t> npy_i64(const std::vector<int64_t>& shape, bool fortran, const std::vector<int64_t>& data) {
    return npy_bytes("<i8", fortran, shape, raw_bytes(data));
}

// 写只含 npy 魔数与头的裸 .npy 文件（截断 / 非 npy 文件用 npy_bytes 的子区间自行构造）。
inline void write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("cannot write " + path);
}

// 写 npz（成员名不带 .npy 后缀时自动补）。成员顺序即文件顺序，全部 STORED。
inline void write_npz(const std::string& path,
                      const std::vector<std::pair<std::string, std::vector<uint8_t>>>& members) {
    auto le16 = [](std::vector<uint8_t>& out, uint16_t v) {
        out.push_back(static_cast<uint8_t>(v));
        out.push_back(static_cast<uint8_t>(v >> 8));
    };
    auto le32 = [](std::vector<uint8_t>& out, uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
    };
    auto crc32 = [](const std::vector<uint8_t>& data) {
        uint32_t crc = 0xffffffffu;
        for (uint8_t b : data) {
            crc ^= b;
            for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
        }
        return ~crc;
    };
    std::vector<uint8_t> file, central;
    for (const auto& [raw_name, data] : members) {
        std::string name = raw_name;
        if (name.size() < 4 || name.substr(name.size() - 4) != ".npy") name += ".npy";
        const uint32_t offset = static_cast<uint32_t>(file.size()), crc = crc32(data),
                       size = static_cast<uint32_t>(data.size());
        le32(file, 0x04034b50u);
        le16(file, 20);
        le16(file, 0);
        le16(file, 0);
        le16(file, 0);
        le16(file, 0);
        le32(file, crc);
        le32(file, size);
        le32(file, size);
        le16(file, static_cast<uint16_t>(name.size()));
        le16(file, 0);
        file.insert(file.end(), name.begin(), name.end());
        file.insert(file.end(), data.begin(), data.end());
        le32(central, 0x02014b50u);
        le16(central, 20);
        le16(central, 20);
        le16(central, 0);
        le16(central, 0);
        le16(central, 0);
        le16(central, 0);
        le32(central, crc);
        le32(central, size);
        le32(central, size);
        le16(central, static_cast<uint16_t>(name.size()));
        le16(central, 0);
        le16(central, 0);
        le16(central, 0);
        le16(central, 0);
        le32(central, 0);
        le32(central, offset);
        central.insert(central.end(), name.begin(), name.end());
    }
    const uint32_t cd_offset = static_cast<uint32_t>(file.size());
    file.insert(file.end(), central.begin(), central.end());
    le32(file, 0x06054b50u);
    le16(file, 0);
    le16(file, 0);
    le16(file, static_cast<uint16_t>(members.size()));
    le16(file, static_cast<uint16_t>(members.size()));
    le32(file, static_cast<uint32_t>(central.size()));
    le32(file, cd_offset);
    le16(file, 0);
    write_file(path, file);
}

// =============================================================================
// 最小 GGUF 写出
// =============================================================================

class GgufWriter {
   public:
    GgufWriter()
        : gctx_(gguf_init_empty()) {}
    ~GgufWriter() {
        if (meta_) ggml_free(meta_);
        if (gctx_) gguf_free(gctx_);
    }
    GgufWriter(const GgufWriter&) = delete;
    GgufWriter& operator=(const GgufWriter&) = delete;

    void u32(const char* key, uint32_t v) {
        gguf_set_val_u32(gctx_, key, v);
    }
    void f32(const char* key, float v) {
        gguf_set_val_f32(gctx_, key, v);
    }
    void boolean(const char* key, bool v) {
        gguf_set_val_bool(gctx_, key, v);
    }
    void str(const char* key, const std::string& v) {
        gguf_set_val_str(gctx_, key, v.c_str());
    }
    void f32_array(const char* key, const std::vector<float>& v) {
        gguf_set_arr_data(gctx_, key, GGUF_TYPE_FLOAT32, v.data(), v.size());
    }
    void i32_array(const char* key, const std::vector<int32_t>& v) {
        gguf_set_arr_data(gctx_, key, GGUF_TYPE_INT32, v.data(), v.size());
    }
    void str_array(const char* key, const std::vector<std::string>& v) {
        std::vector<const char*> ptrs;
        ptrs.reserve(v.size());
        for (const auto& s : v) ptrs.push_back(s.c_str());
        gguf_set_arr_str(gctx_, key, ptrs.data(), v.size());
    }

    // 记录一个张量：src 为 F32 源数据（按 ne 连续、ne[0] 最快），写出时转为 type。
    // 元素数与 ne 不符视为夹具错误，直接拒绝（避免被静默截断成错误权重）。
    void tensor(const std::string& name, ggml_type type, std::vector<int64_t> ne, std::vector<float> src) {
        size_t n = 1;
        for (int64_t d : ne) n *= static_cast<size_t>(d);
        if (src.size() != n) {
            std::string shape;
            for (size_t i = 0; i < ne.size(); ++i) shape += (i ? "," : "") + std::to_string(ne[i]);
            throw std::runtime_error("fixture tensor " + name + " expects " + std::to_string(n) + " elements for ne=[" +
                                     shape + "], got " + std::to_string(src.size()));
        }
        pending_.push_back(Pending{name, type, std::move(ne), std::move(src)});
    }
    void tensor_f32(const std::string& name, std::vector<int64_t> ne, std::vector<float> src) {
        tensor(name, GGML_TYPE_F32, std::move(ne), std::move(src));
    }
    void tensor_f16(const std::string& name, std::vector<int64_t> ne, std::vector<float> src) {
        tensor(name, GGML_TYPE_F16, std::move(ne), std::move(src));
    }

    bool write(const std::string& path) {
        size_t bytes = 0;
        for (const auto& p : pending_) {
            size_t rows = 1;
            for (size_t i = 1; i < p.ne.size(); ++i) rows *= static_cast<size_t>(p.ne[i]);
            bytes += ggml_row_size(p.type, p.ne[0]) * rows;
        }
        const size_t overhead = ggml_tensor_overhead() * (pending_.size() + 2) + 4096;
        ggml_init_params params = {static_cast<size_t>(overhead + bytes + 64 * pending_.size()), nullptr, false};
        meta_ = ggml_init(params);
        if (!meta_) return false;
        for (const auto& p : pending_) {
            ggml_tensor* t = ggml_new_tensor(meta_, p.type, static_cast<int>(p.ne.size()), p.ne.data());
            ggml_set_name(t, p.name.c_str());
            if (p.type == GGML_TYPE_F32) {
                std::memcpy(t->data, p.src.data(), p.src.size() * sizeof(float));
            } else if (p.type == GGML_TYPE_F16) {
                ggml_get_type_traits(GGML_TYPE_F16)
                    ->from_float_ref(p.src.data(), static_cast<ggml_fp16_t*>(t->data),
                                     static_cast<int64_t>(p.src.size()));
            } else {
                size_t rows = 1;
                for (size_t i = 1; i < p.ne.size(); ++i) rows *= static_cast<size_t>(p.ne[i]);
                ggml_quantize_chunk(p.type, p.src.data(), t->data, 0, static_cast<int64_t>(rows), p.ne[0], nullptr);
            }
            gguf_add_tensor(gctx_, t);
        }
        return gguf_write_to_file(gctx_, path.c_str(), /*only_meta=*/false);
    }

   private:
    struct Pending {
        std::string name;
        ggml_type type;
        std::vector<int64_t> ne;
        std::vector<float> src;
    };
    std::vector<Pending> pending_;
    gguf_context* gctx_ = nullptr;
    ggml_context* meta_ = nullptr;
};

// 顺序写入时每个张量的期望字节数（断言用）。
inline size_t tensor_bytes(ggml_type type, const std::vector<int64_t>& ne) {
    size_t rows = 1;
    for (size_t i = 1; i < ne.size(); ++i) rows *= static_cast<size_t>(ne[i]);
    return ggml_row_size(type, ne[0]) * rows;
}

}  // namespace vt

#endif  // VOXCPM_TEST_FIXTURES_H
