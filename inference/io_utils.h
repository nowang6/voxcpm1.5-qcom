/**
 * @file io_utils.h
 * @brief 工具共享 IO 助手（npz / wav / json / 对拍统计）
 *
 * 工具侧 header-only 公共件，从既有工具（base_lm_forward.cpp 的 npz 读取 +
 * 对拍统计、vae_decode_mock.cpp 的 wav 读写 + MiniJson、dit_forward.cpp 的
 * 布局转换）提取合并。与"mock"无关：npz 读取同时服务运行时资产
 * （prompt_feat 音色 latent）与 QA golden，wav 写出是 tts-bin 的产物路径，
 * 对拍统计仅 QA 模式使用。原名 mock_io.h。
 *
 * 与各工具内复制版的差异：
 * - npy dtype 支持 <f4 / <f8 / <i4 / <i8（lm_init 的 *_t_prefill、lm_steps
 *   的 position 是 int64），统一落到 float 向量（|v| < 2^24 精度无损，超限
 *   报错）；
 * - npy shape "()" 标量按 [1] 处理；
 * - npz 成员名带不带 ".npy" 后缀均可。
 */

#ifndef VOXCPM_IO_UTILS_H
#define VOXCPM_IO_UTILS_H

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace vio {

// =============================================================================
// 错误
// =============================================================================

[[noreturn]] inline void die(const std::string& msg) {
    std::fprintf(stderr, "[io_utils] %s\n", msg.c_str());
    std::exit(1);
}

// =============================================================================
// 简易 npz/npy 读取（仅 STORED zip 条目）
// =============================================================================

struct NpyArray {
    std::vector<int64_t> shape;
    bool fortran_order = false;
    std::string descr;        // "<f4" / "<f8" / "<i4" / "<i8"
    std::vector<float> data;  // 统一转成 float（见文件头注释）

    bool empty() const {
        return data.empty();
    }
    int64_t dim(size_t k) const {
        return k < shape.size() ? shape[k] : 1;
    }
    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        return n;
    }
};

inline uint16_t le_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t le_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

struct ZipEntry {
    std::string name;
    uint16_t method = 0;
    uint32_t uncompressed_size = 0;
    uint32_t local_header_offset = 0;
};

inline std::vector<ZipEntry> read_zip_entries(const std::vector<uint8_t>& file, const std::string& path) {
    constexpr uint32_t kEocdSig = 0x06054b50;
    constexpr uint32_t kCdirSig = 0x02014b50;
    if (file.size() < 22) die("npz too small: " + path);

    size_t eocd = SIZE_MAX;
    const size_t lowest = file.size() > (22 + 65535) ? file.size() - 22 - 65535 : 0;
    for (size_t i = file.size() - 22 + 1; i-- > lowest;) {
        if (le_u32(file.data() + i) == kEocdSig) {
            eocd = i;
            break;
        }
    }
    if (eocd == SIZE_MAX) die("npz has no EOCD: " + path);

    const uint16_t entry_count = le_u16(file.data() + eocd + 10);
    const uint32_t cd_offset = le_u32(file.data() + eocd + 16);
    if (static_cast<size_t>(cd_offset) + 46 > file.size()) die("npz central directory out of range: " + path);

    std::vector<ZipEntry> entries;
    entries.reserve(entry_count);
    size_t pos = cd_offset;
    for (uint16_t i = 0; i < entry_count; ++i) {
        if (pos + 46 > file.size() || le_u32(file.data() + pos) != kCdirSig)
            die("npz central directory corrupted: " + path);
        ZipEntry e;
        e.method = le_u16(file.data() + pos + 10);
        e.uncompressed_size = le_u32(file.data() + pos + 24);
        const uint16_t name_len = le_u16(file.data() + pos + 28);
        const uint16_t extra_len = le_u16(file.data() + pos + 30);
        const uint16_t comment_len = le_u16(file.data() + pos + 32);
        e.local_header_offset = le_u32(file.data() + pos + 42);
        pos += 46;
        if (pos + name_len > file.size()) die("npz entry name out of range: " + path);
        e.name.assign(reinterpret_cast<const char*>(file.data() + pos), name_len);
        pos += name_len + extra_len + comment_len;
        entries.push_back(std::move(e));
    }
    return entries;
}

inline std::vector<uint8_t> extract_zip_member(const std::vector<uint8_t>& file, const ZipEntry& e,
                                               const std::string& path) {
    if (e.method != 0) die("npz member is compressed: " + e.name);
    if (e.local_header_offset + 30 > file.size() || le_u32(file.data() + e.local_header_offset) != 0x04034b50)
        die("npz local header corrupted: " + e.name + " in " + path);
    const uint8_t* local = file.data() + e.local_header_offset;
    const uint16_t name_len = le_u16(local + 26);
    const uint16_t extra_len = le_u16(local + 28);
    const size_t data_offset = e.local_header_offset + 30 + name_len + extra_len;
    if (data_offset + e.uncompressed_size > file.size()) die("npz member data out of range: " + e.name);
    return std::vector<uint8_t>(file.begin() + static_cast<std::ptrdiff_t>(data_offset),
                                file.begin() + static_cast<std::ptrdiff_t>(data_offset + e.uncompressed_size));
}

inline void parse_npy_header(const std::string& header, std::string& descr, bool& fortran_order,
                             std::vector<int64_t>& shape) {
    auto find_quoted = [&](const char* key) -> std::string {
        size_t pos = header.find(key);
        if (pos == std::string::npos) die("npy header missing " + std::string(key));
        size_t q1 = header.find('\'', pos + std::strlen(key));
        size_t q2 = q1 == std::string::npos ? std::string::npos : header.find('\'', q1 + 1);
        if (q1 == std::string::npos || q2 == std::string::npos) die("npy header malformed near " + std::string(key));
        return header.substr(q1 + 1, q2 - q1 - 1);
    };
    descr = find_quoted("'descr'");

    fortran_order = false;
    size_t op = header.find("'fortran_order':");
    if (op != std::string::npos) {
        size_t cl = header.find(')', op);
        if (cl != std::string::npos && header.find("True", op) < cl) fortran_order = true;
    }

    size_t sk = header.find("'shape':");
    if (sk == std::string::npos) die("npy header missing 'shape'");
    size_t o = header.find('(', sk);
    size_t c = header.find(')', sk);
    if (o == std::string::npos || c == std::string::npos || c < o) die("npy header malformed 'shape'");
    std::istringstream iss(header.substr(o + 1, c - o - 1));
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        size_t b = 0, e = tok.size();
        while (b < e && std::isspace(static_cast<unsigned char>(tok[b]))) ++b;
        while (e > b && std::isspace(static_cast<unsigned char>(tok[e - 1]))) --e;
        if (b == e) continue;  // 末尾空 token（"(..., )"）
        shape.push_back(std::stoll(tok.substr(b, e - b)));
    }
    // shape "()" 标量按 [1] 处理（lm_init 的 *_t_prefill）
    if (shape.empty()) shape.push_back(1);
}

// 成员缺失返回空 NpyArray（data.empty()）
inline NpyArray read_npz_array(const std::string& path, const std::string& member) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) die("Failed to open npz: " + path);
    std::vector<uint8_t> file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    const auto entries = read_zip_entries(file, path);
    std::string want = member;
    if (want.size() < 4 || want.substr(want.size() - 4) != ".npy") want += ".npy";
    auto it = std::find_if(entries.begin(), entries.end(), [&](const ZipEntry& e) { return e.name == want; });
    if (it == entries.end()) return {};
    const std::vector<uint8_t> raw = extract_zip_member(file, *it, path);

    if (raw.size() < 10 || std::memcmp(raw.data(), "\x93NUMPY", 6) != 0) die("npz member is not npy: " + member);
    const uint8_t major = raw[6];
    size_t header_len = 0, data_offset = 0;
    if (major == 1) {
        header_len = le_u16(raw.data() + 8);
        data_offset = 10;
    } else if (major == 2) {
        header_len = le_u32(raw.data() + 8);
        data_offset = 12;
    } else
        die("unsupported npy version");
    if (data_offset + header_len > raw.size()) die("npy header out of range");
    const std::string header(reinterpret_cast<const char*>(raw.data()) + data_offset, header_len);

    NpyArray arr;
    parse_npy_header(header, arr.descr, arr.fortran_order, arr.shape);
    const size_t total = arr.numel();

    // 统一转 float：f32/f64 直接读；i32/i64 逐元素转（|v| < 2^24 无损）
    if (arr.descr == "<f4" || arr.descr == "float32") {
        if (data_offset + header_len + total * sizeof(float) > raw.size()) die("npy data out of range");
        arr.data.resize(total);
        std::memcpy(arr.data.data(), raw.data() + data_offset + header_len, total * sizeof(float));
    } else if (arr.descr == "<f8" || arr.descr == "float64") {
        if (data_offset + header_len + total * sizeof(double) > raw.size()) die("npy data out of range");
        arr.data.resize(total);
        for (size_t i = 0; i < total; ++i) {
            double v;
            std::memcpy(&v, raw.data() + data_offset + header_len + i * sizeof(double), sizeof(double));
            arr.data[i] = static_cast<float>(v);
        }
    } else if (arr.descr == "<i4" || arr.descr == "int32") {
        if (data_offset + header_len + total * sizeof(int32_t) > raw.size()) die("npy data out of range");
        arr.data.resize(total);
        for (size_t i = 0; i < total; ++i) {
            int32_t v;
            std::memcpy(&v, raw.data() + data_offset + header_len + i * sizeof(int32_t), sizeof(int32_t));
            if (std::abs(static_cast<double>(v)) >= 16777216.0)
                die("npy int32 value out of float-exact range: " + std::to_string(v));
            arr.data[i] = static_cast<float>(v);
        }
    } else if (arr.descr == "<i8" || arr.descr == "int64") {
        if (data_offset + header_len + total * sizeof(int64_t) > raw.size()) die("npy data out of range");
        arr.data.resize(total);
        for (size_t i = 0; i < total; ++i) {
            int64_t v;
            std::memcpy(&v, raw.data() + data_offset + header_len + i * sizeof(int64_t), sizeof(int64_t));
            if (std::abs(static_cast<double>(v)) >= 16777216.0)
                die("npy int64 value out of float-exact range: " + std::to_string(v));
            arr.data[i] = static_cast<float>(v);
        }
    } else {
        die("unsupported npy dtype: '" + arr.descr + "'");
    }
    return arr;
}

// =============================================================================
// 布局转换（PyTorch 行主序 → ggml 列主序）
// =============================================================================

// PyTorch [1, C, T] 行主序 → ggml ne=[C, T] 列主序（data[c + t*C]）。
// DiT 输入（mu 之外的 cond/x0/latent）与 VAE 无关的特征类张量用这个。
inline std::vector<float> npy_to_2d_ct(const NpyArray& a, int expected_c, int expected_t) {
    if (a.shape.size() != 3 || a.dim(0) != 1) die("expected [1, C, T], got dim=" + std::to_string(a.shape.size()));
    const int64_t C = a.dim(1);
    const int64_t T = a.dim(2);
    if (C != expected_c) die("channel mismatch: npz=" + std::to_string(C) + " vs model=" + std::to_string(expected_c));
    if (T != expected_t)
        die("patch_size 不符，疑为旧模型夹具残留，请完整替换 mock 目录: npz=" + std::to_string(T) +
            " vs model=" + std::to_string(expected_t));
    std::vector<float> out(static_cast<size_t>(C) * static_cast<size_t>(T));
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t t = 0; t < T; ++t) {
            const size_t src = a.fortran_order
                                   ? static_cast<size_t>(c) + static_cast<size_t>(t) * static_cast<size_t>(C)
                                   : static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(t);
            out[static_cast<size_t>(c) + static_cast<size_t>(t) * static_cast<size_t>(C)] = a.data[src];
        }
    }
    return out;
}

// PyTorch [1, H] 行主序 → ggml ne=[H, 1]，内存布局逐元素一致
inline std::vector<float> npy_to_1d(const NpyArray& a, int expected_h) {
    if (a.shape.size() != 2 || a.dim(0) != 1) die("expected [1, H], got dim=" + std::to_string(a.shape.size()));
    if (a.dim(1) != expected_h)
        die("hidden mismatch: npz=" + std::to_string(a.dim(1)) + " vs model=" + std::to_string(expected_h));
    return a.data;  // 已是逐元素 float
}

// PyTorch [1, C, T]（C 序/F 序均支持）→ VAE 流式解码输入布局
// flat[c*T + t]（= ggml ne=[T, C] 列主序 (t,c) at t + c*T）。录制侧 window z
// 为 F 序存储（record_mock 保存 torch latent 时未 contig），与 dit 系特征
// 张量（C 序）不同，必须走本助手而非直拷。
inline std::vector<float> npy_channels_to_latent(const NpyArray& a, int expected_c) {
    if (a.shape.size() != 3 || a.dim(0) != 1) die("expected [1, C, T], got dim=" + std::to_string(a.shape.size()));
    const int64_t C = a.dim(1);
    const int64_t T = a.dim(2);
    if (C != expected_c)
        die("latent channel mismatch: npz=" + std::to_string(C) + " vs model=" + std::to_string(expected_c));
    std::vector<float> out(static_cast<size_t>(C) * static_cast<size_t>(T));
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t t = 0; t < T; ++t) {
            const size_t src = a.fortran_order
                                   ? static_cast<size_t>(c) + static_cast<size_t>(t) * static_cast<size_t>(C)
                                   : static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(t);
            out[static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(t)] = a.data[src];
        }
    }
    return out;
}

// PyTorch [N, D]（或 [1, N, D]）行主序 → ggml ne=[D, N]，内存布局逐元素
// 一致（行主序 (n,d) 偏移 n*D+d == 列主序 (d,n) 偏移 d+n*D）。FE 的
// pred_feat [P=4, D=64] → ne=[64, 4] 用这个。
inline std::vector<float> npy_rowmajor_as_ct(const NpyArray& a, int64_t expect_rows, int64_t expect_cols) {
    if (a.numel() != static_cast<size_t>(expect_rows * expect_cols))
        die("rowmajor shape mismatch: numel=" + std::to_string(a.numel()));
    return a.data;
}

// =============================================================================
// 对拍统计（max|Δ| + Pearson）
// =============================================================================

struct DiffStats {
    float max_abs = 0.0f;
    double sum_xy = 0.0, sum_x = 0.0, sum_y = 0.0, sum_xx = 0.0, sum_yy = 0.0;
    size_t n = 0;
    void merge(const DiffStats& o) {
        if (o.max_abs > max_abs) max_abs = o.max_abs;
        sum_xy += o.sum_xy;
        sum_x += o.sum_x;
        sum_y += o.sum_y;
        sum_xx += o.sum_xx;
        sum_yy += o.sum_yy;
        n += o.n;
    }
};

inline DiffStats compare(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size())
        die("compare: size mismatch " + std::to_string(got.size()) + " vs " + std::to_string(ref.size()));
    DiffStats s;
    s.n = got.size();
    for (size_t i = 0; i < got.size(); ++i) {
        const float d = std::fabs(got[i] - ref[i]);
        if (d > s.max_abs) s.max_abs = d;
        s.sum_xy += static_cast<double>(got[i]) * ref[i];
        s.sum_x += got[i];
        s.sum_y += ref[i];
        s.sum_xx += static_cast<double>(got[i]) * got[i];
        s.sum_yy += static_cast<double>(ref[i]) * ref[i];
    }
    return s;
}

inline float pearson(const DiffStats& s) {
    if (s.n == 0) return 1.0f;
    const double n = static_cast<double>(s.n);
    const double cov = s.sum_xy - s.sum_x * s.sum_y / n;
    const double vx = s.sum_xx - s.sum_x * s.sum_x / n;
    const double vy = s.sum_yy - s.sum_y * s.sum_y / n;
    const double den = std::sqrt(std::max(vx * vy, 1e-30));
    return static_cast<float>(cov / den);
}

inline float cosine(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size() || got.empty()) die("cosine: size mismatch");
    double dot = 0.0, nx = 0.0, ny = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        dot += static_cast<double>(got[i]) * ref[i];
        nx += static_cast<double>(got[i]) * got[i];
        ny += static_cast<double>(ref[i]) * ref[i];
    }
    return static_cast<float>(dot / std::sqrt(std::max(nx * ny, 1e-30)));
}

// =============================================================================
// WAV 读写（最小 RIFF 实现，与 vae_decode_mock.cpp 口径一致）
// =============================================================================

struct WavData {
    int sample_rate = 0;
    int channels = 0;
    std::vector<float> samples;  // 已归一化到 [-1, 1]
};

inline uint16_t wav_read_le_u16(std::istream& in) {
    uint8_t b[2] = {0, 0};
    in.read(reinterpret_cast<char*>(b), 2);
    return static_cast<uint16_t>(b[0] | (static_cast<uint16_t>(b[1]) << 8));
}

inline uint32_t wav_read_le_u32(std::istream& in) {
    uint8_t b[4] = {0, 0, 0, 0};
    in.read(reinterpret_cast<char*>(b), 4);
    return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) | (static_cast<uint32_t>(b[2]) << 16) |
           (static_cast<uint32_t>(b[3]) << 24);
}

inline WavData read_wav_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) die("Failed to open WAV file: " + path);

    char riff[4] = {0};
    char wave[4] = {0};
    in.read(riff, 4);
    (void)wav_read_le_u32(in);
    in.read(wave, 4);
    if (std::string(riff, 4) != "RIFF" || std::string(wave, 4) != "WAVE") die("Invalid WAV header: " + path);

    uint16_t audio_format = 0;
    uint16_t num_channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    std::vector<uint8_t> data_chunk;

    while (in && (!sample_rate || data_chunk.empty())) {
        char chunk_id[4] = {0};
        in.read(chunk_id, 4);
        if (in.gcount() != 4) break;
        const uint32_t chunk_size = wav_read_le_u32(in);
        const std::string id(chunk_id, 4);

        if (id == "fmt ") {
            audio_format = wav_read_le_u16(in);
            num_channels = wav_read_le_u16(in);
            sample_rate = wav_read_le_u32(in);
            (void)wav_read_le_u32(in);
            (void)wav_read_le_u16(in);
            bits_per_sample = wav_read_le_u16(in);
            if (chunk_size > 16) in.seekg(static_cast<std::streamoff>(chunk_size - 16), std::ios::cur);
        } else if (id == "data") {
            data_chunk.resize(chunk_size);
            in.read(reinterpret_cast<char*>(data_chunk.data()), static_cast<std::streamsize>(chunk_size));
        } else {
            in.seekg(static_cast<std::streamoff>(chunk_size), std::ios::cur);
        }
        if (chunk_size % 2 != 0) in.seekg(1, std::ios::cur);
    }

    if (sample_rate == 0 || num_channels == 0 || data_chunk.empty()) die("Incomplete WAV file: " + path);
    if (audio_format != 1 && audio_format != 3)
        die("Unsupported WAV format in " + path + " (only PCM/float supported)");

    const size_t bytes_per_sample = static_cast<size_t>(bits_per_sample) / 8;
    if (bytes_per_sample == 0) die("Invalid bits-per-sample in WAV file: " + path);

    const size_t frame_count = data_chunk.size() / (bytes_per_sample * num_channels);
    std::vector<float> samples(frame_count * num_channels, 0.0f);

    size_t offset = 0;
    for (size_t i = 0; i < frame_count * num_channels; ++i) {
        if (audio_format == 3 && bits_per_sample == 32) {
            float v = 0.0f;
            std::memcpy(&v, data_chunk.data() + offset, sizeof(float));
            samples[i] = v;
        } else if (audio_format == 1 && bits_per_sample == 16) {
            const int16_t v =
                static_cast<int16_t>(data_chunk[offset] | (static_cast<uint16_t>(data_chunk[offset + 1]) << 8));
            samples[i] = static_cast<float>(v) / 32768.0f;
        } else if (audio_format == 1 && bits_per_sample == 24) {
            int32_t v =
                (static_cast<int32_t>(data_chunk[offset]) | (static_cast<int32_t>(data_chunk[offset + 1]) << 8) |
                 (static_cast<int32_t>(data_chunk[offset + 2]) << 16));
            if (v & 0x800000) v |= ~0xFFFFFF;
            samples[i] = static_cast<float>(v) / 8388608.0f;
        } else if (audio_format == 1 && bits_per_sample == 32) {
            int32_t v = 0;
            std::memcpy(&v, data_chunk.data() + offset, sizeof(int32_t));
            samples[i] = static_cast<float>(v) / 2147483648.0f;
        } else {
            die("Unsupported WAV bit depth in WAV file: " + path);
        }
        offset += bytes_per_sample;
    }

    return WavData{static_cast<int>(sample_rate), static_cast<int>(num_channels), std::move(samples)};
}

// float 波形写 16bit PCM 单声道 WAV
inline void write_wav_pcm16(const std::string& path, const std::vector<float>& audio, int sample_rate) {
    const std::filesystem::path output_path(path);
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path());
    }

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) die("Failed to open output WAV file: " + path);

    const uint16_t channels = 1;
    const uint16_t bits_per_sample = 16;
    const uint32_t byte_rate = static_cast<uint32_t>(sample_rate) * channels * (bits_per_sample / 8);
    const uint16_t block_align = channels * (bits_per_sample / 8);
    const uint32_t data_size = static_cast<uint32_t>(audio.size() * sizeof(int16_t));
    const uint32_t riff_size = 36 + data_size;

    out.write("RIFF", 4);
    out.write(reinterpret_cast<const char*>(&riff_size), 4);
    out.write("WAVE", 4);

    const uint32_t fmt_size = 16;
    const uint16_t audio_format = 1;
    out.write("fmt ", 4);
    out.write(reinterpret_cast<const char*>(&fmt_size), 4);
    out.write(reinterpret_cast<const char*>(&audio_format), 2);
    out.write(reinterpret_cast<const char*>(&channels), 2);
    out.write(reinterpret_cast<const char*>(&sample_rate), 4);
    out.write(reinterpret_cast<const char*>(&byte_rate), 4);
    out.write(reinterpret_cast<const char*>(&block_align), 2);
    out.write(reinterpret_cast<const char*>(&bits_per_sample), 2);

    out.write("data", 4);
    out.write(reinterpret_cast<const char*>(&data_size), 4);
    for (float sample : audio) {
        const float clamped = std::max(-1.0f, std::min(1.0f, sample));
        const int16_t pcm = static_cast<int16_t>(std::lrint(clamped * 32767.0f));
        out.write(reinterpret_cast<const char*>(&pcm), sizeof(int16_t));
    }
}

// =============================================================================
// 极简 JSON 解析器（只用于读 manifest.json，无外部依赖）
// 自 vae_decode_mock.cpp 原样提取。
// =============================================================================

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<JsonValue> array;
    std::map<std::string, JsonValue> object;

    const JsonValue* find(const char* key) const {
        if (type != Type::Object) return nullptr;
        const auto it = object.find(key);
        return it == object.end() ? nullptr : &it->second;
    }
};

class MiniJsonParser {
   public:
    explicit MiniJsonParser(const std::string& src)
        : src_(src) {}

    JsonValue parse() {
        skip_whitespace();
        JsonValue value = parse_value();
        skip_whitespace();
        if (pos_ != src_.size()) {
            die("JSON: trailing content at offset " + std::to_string(pos_));
        }
        return value;
    }

   private:
    const std::string& src_;
    size_t pos_ = 0;

    [[noreturn]] void error(const std::string& message) const {
        die("JSON: " + message + " (offset " + std::to_string(pos_) + ")");
    }

    void skip_whitespace() {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const {
        if (pos_ >= src_.size()) error("unexpected end of input");
        return src_[pos_];
    }

    void expect(char c) {
        if (peek() != c) error(std::string("expected '") + c + "'");
        ++pos_;
    }

    bool consume_literal(const char* literal) {
        const size_t len = std::strlen(literal);
        if (src_.compare(pos_, len, literal) == 0) {
            pos_ += len;
            return true;
        }
        return false;
    }

    JsonValue parse_value() {
        const char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            JsonValue value;
            value.type = JsonValue::Type::String;
            value.string = parse_string();
            return value;
        }
        if (consume_literal("true")) {
            JsonValue value;
            value.type = JsonValue::Type::Bool;
            value.boolean = true;
            return value;
        }
        if (consume_literal("false")) {
            JsonValue value;
            value.type = JsonValue::Type::Bool;
            value.boolean = false;
            return value;
        }
        if (consume_literal("null")) return JsonValue{};
        return parse_number();
    }

    JsonValue parse_object() {
        expect('{');
        JsonValue value;
        value.type = JsonValue::Type::Object;
        skip_whitespace();
        if (peek() == '}') {
            ++pos_;
            return value;
        }
        while (true) {
            skip_whitespace();
            std::string key = parse_string();
            skip_whitespace();
            expect(':');
            skip_whitespace();
            value.object.emplace(std::move(key), parse_value());
            skip_whitespace();
            const char c = peek();
            if (c == ',') {
                ++pos_;
                continue;
            }
            if (c == '}') {
                ++pos_;
                return value;
            }
            error("expected ',' or '}' in object");
        }
    }

    JsonValue parse_array() {
        expect('[');
        JsonValue value;
        value.type = JsonValue::Type::Array;
        skip_whitespace();
        if (peek() == ']') {
            ++pos_;
            return value;
        }
        while (true) {
            skip_whitespace();
            value.array.push_back(parse_value());
            skip_whitespace();
            const char c = peek();
            if (c == ',') {
                ++pos_;
                continue;
            }
            if (c == ']') {
                ++pos_;
                return value;
            }
            error("expected ',' or ']' in array");
        }
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            if (pos_ >= src_.size()) error("unterminated string");
            const char c = src_[pos_++];
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= src_.size()) error("unterminated escape");
            const char esc = src_[pos_++];
            switch (esc) {
                case '"':
                    out.push_back('"');
                    break;
                case '\\':
                    out.push_back('\\');
                    break;
                case '/':
                    out.push_back('/');
                    break;
                case 'b':
                    out.push_back('\b');
                    break;
                case 'f':
                    out.push_back('\f');
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                case 'u': {
                    const uint32_t cp = decode_unicode_escape(parse_hex4());
                    append_utf8(out, cp);
                    break;
                }
                default:
                    error("invalid escape sequence");
            }
        }
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > src_.size()) error("truncated \\u escape");
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            value <<= 4;
            if (c >= '0' && c <= '9')
                value |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f')
                value |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F')
                value |= static_cast<uint32_t>(c - 'A' + 10);
            else
                error("invalid hex digit in \\u escape");
        }
        return value;
    }

    uint32_t decode_unicode_escape(uint32_t cp) {
        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
            const size_t saved = pos_;
            pos_ += 2;
            const uint32_t low = parse_hex4();
            if (low >= 0xDC00 && low <= 0xDFFF) {
                return 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
            }
            pos_ = saved;
        }
        return cp;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    JsonValue parse_number() {
        const size_t start = pos_;
        if (pos_ < src_.size() && (src_[pos_] == '-' || src_[pos_] == '+')) ++pos_;
        while (pos_ < src_.size() &&
               (std::isdigit(static_cast<unsigned char>(src_[pos_])) != 0 || src_[pos_] == '.' || src_[pos_] == 'e' ||
                src_[pos_] == 'E' || src_[pos_] == '-' || src_[pos_] == '+')) {
            ++pos_;
        }
        if (pos_ == start) error("invalid value");
        JsonValue value;
        value.type = JsonValue::Type::Number;
        value.number = std::stod(src_.substr(start, pos_ - start));
        return value;
    }
};

inline std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) die("Failed to open file: " + path);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

inline JsonValue parse_json_file(const std::string& path) {
    return MiniJsonParser(read_text_file(path)).parse();
}

}  // namespace vio

#endif  // VOXCPM_IO_UTILS_H
