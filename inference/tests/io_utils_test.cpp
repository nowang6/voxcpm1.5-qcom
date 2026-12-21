/**
 * @file io_utils_test.cpp
 * @brief io_utils.h：最小 NPY/NPZ 的 C/F 顺序与异常、布局转换、PCM16 WAV 读写、JSON 解析、对拍统计
 *
 * 文件在进程内生成（最小 npy v1.0 / STORED zip / RIFF），写入临时目录。终止进程的错误路径
 * （vio::die）用 fork + 重新执行自身（--die-case）核对退出码 1 与 stderr 诊断。
 */

#include "io_utils.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "fixtures.h"
#include "test_utils.h"

namespace {

// =============================================================================
// 子进程错误路径：按名称构造夹具并触发 vio::die；返回 2 表示未触发（父进程判失败）
// =============================================================================

vt::TempDir& case_dir() {
    static vt::TempDir dir("io-utils-case-");
    return dir;
}

std::vector<uint8_t> npy_cut(const std::vector<uint8_t>& bytes, size_t keep) {
    return std::vector<uint8_t>(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(keep));
}

// 手工拼 STORED zip（可指定 method / 截断），用于异常 npz
std::vector<uint8_t> zip_member(const std::string& name, const std::vector<uint8_t>& data, uint16_t method) {
    std::vector<uint8_t> out, central;
    auto le16 = [&out](uint16_t v) {
        out.push_back(v);
        out.push_back(v >> 8);
    };
    auto le32 = [&out](uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
    };
    auto c16 = [&central](uint16_t v) {
        central.push_back(v);
        central.push_back(v >> 8);
    };
    auto c32 = [&central](uint32_t v) {
        for (int i = 0; i < 4; ++i) central.push_back(static_cast<uint8_t>(v >> (8 * i)));
    };
    auto e16 = [&out](uint16_t v) {
        out.push_back(v);
        out.push_back(v >> 8);
    };
    auto e32 = [&out](uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
    };
    le32(0x04034b50u);
    le16(20);
    le16(0);
    le16(method);
    le16(0);
    le16(0);
    le32(0);  // crc（读取器不校验）
    le32(static_cast<uint32_t>(data.size()));
    le32(static_cast<uint32_t>(data.size()));
    le16(static_cast<uint16_t>(name.size()));
    le16(0);
    out.insert(out.end(), name.begin(), name.end());
    out.insert(out.end(), data.begin(), data.end());
    c32(0x02014b50u);
    c16(20);
    c16(20);
    c16(0);
    c16(method);
    c16(0);
    c16(0);
    c32(0);
    c32(static_cast<uint32_t>(data.size()));
    c32(static_cast<uint32_t>(data.size()));
    c16(static_cast<uint16_t>(name.size()));
    c16(0);
    c16(0);
    c16(0);
    c16(0);
    c32(0);
    c32(0);
    central.insert(central.end(), name.begin(), name.end());
    const uint32_t cd_offset = static_cast<uint32_t>(out.size());
    out.insert(out.end(), central.begin(), central.end());
    e32(0x06054b50u);
    e16(0);
    e16(0);
    e16(1);
    e16(1);
    e32(static_cast<uint32_t>(central.size()));
    e32(cd_offset);
    e16(0);
    return out;
}

int die_case(const std::string& name) {
    vt::TempDir& dir = case_dir();
    const std::vector<float> two{1.0f, 2.0f};
    if (name == "npz-too-small") {
        vt::write_file(dir.path("a.npz"), {1, 2, 3});
        vio::read_npz_array(dir.path("a.npz"), "x");
    } else if (name == "npz-no-eocd") {
        std::vector<uint8_t> bytes(64, 0);
        vt::write_file(dir.path("a.npz"), bytes);
        vio::read_npz_array(dir.path("a.npz"), "x");
    } else if (name == "npz-compressed") {
        vt::write_file(dir.path("a.npz"), zip_member("x.npy", vt::npy_f32({2}, false, two), /*method=*/8));
        vio::read_npz_array(dir.path("a.npz"), "x");
    } else if (name == "npz-not-npy") {
        vt::write_file(dir.path("a.npz"), zip_member("x.npy", {'N', 'O', 'T', 'N', 'P', 'Y', 0, 0, 0, 0, 0, 0}, 0));
        vio::read_npz_array(dir.path("a.npz"), "x");
    } else if (name == "npy-data-truncated") {
        const auto full = vt::npy_f32({4}, false, {1, 2, 3, 4});
        vt::write_file(dir.path("a.npz"), zip_member("x.npy", npy_cut(full, full.size() - 4), 0));
        vio::read_npz_array(dir.path("a.npz"), "x");
    } else if (name == "npy-unsupported-dtype") {
        vt::write_file(dir.path("a.npz"), zip_member("x.npy", vt::npy_bytes("<i2", false, {2}, {1, 0, 2, 0}), 0));
        vio::read_npz_array(dir.path("a.npz"), "x");
    } else if (name == "npy-int64-out-of-range") {
        const int64_t big = 1LL << 24;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&big);
        vt::write_file(dir.path("a.npz"),
                       zip_member("x.npy", vt::npy_bytes("<i8", false, {1}, std::vector<uint8_t>(p, p + 8)), 0));
        vio::read_npz_array(dir.path("a.npz"), "x");
    } else if (name == "npy-header-missing") {
        // 头缺 'descr'
        std::string header = "{'fortran_order': False, 'shape': (2,), }";
        std::vector<uint8_t> raw{0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, static_cast<uint8_t>(header.size()), 0};
        raw.insert(raw.end(), header.begin(), header.end());
        vt::write_file(dir.path("a.npz"), zip_member("x.npy", raw, 0));
        vio::read_npz_array(dir.path("a.npz"), "x");
    } else if (name == "npy-open-missing") {
        vio::read_npz_array(dir.path("nonexistent.npz"), "x");
    } else if (name == "ct-channel-mismatch") {
        vio::NpyArray a;
        a.shape = {1, 3, 2};
        a.data = {1, 2, 3, 4, 5, 6};
        vio::npy_to_2d_ct(a, /*expected_c=*/64, /*expected_t=*/2);
    } else if (name == "ct-patch-mismatch") {
        vio::NpyArray a;
        a.shape = {1, 64, 2};  // 旧模型夹具 patch_size=2
        a.data.assign(128, 0.0f);
        vio::npy_to_2d_ct(a, 64, 4);
    } else if (name == "wav-invalid-header") {
        vt::write_file(dir.path("a.wav"), {'N', 'O', 'T', 'W', 'A', 'V', 'E', 0, 0, 0, 0, 0});
        vio::read_wav_file(dir.path("a.wav"));
    } else if (name == "wav-incomplete") {
        vio::write_wav_pcm16(dir.path("a.wav"), {}, 16000);
        vio::read_wav_file(dir.path("a.wav"));  // 空 data 块 → Incomplete
    } else if (name == "wav-unsupported-format") {
        std::vector<uint8_t> wav{'R', 'I', 'F', 'F', 36, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ', 16, 0, 0, 0};
        const uint16_t fmt = 0x55, ch = 1, bits = 16;
        const uint32_t sr = 16000, br = 32000;
        const uint8_t* f = reinterpret_cast<const uint8_t*>(&fmt);
        wav.insert(wav.end(), f, f + 2);
        const uint8_t* c = reinterpret_cast<const uint8_t*>(&ch);
        wav.insert(wav.end(), c, c + 2);
        const uint8_t* s = reinterpret_cast<const uint8_t*>(&sr);
        wav.insert(wav.end(), s, s + 4);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&br);
        wav.insert(wav.end(), b, b + 4);
        const uint8_t* ba = reinterpret_cast<const uint8_t*>(&ch);
        wav.insert(wav.end(), ba, ba + 2);  // block_align = 2（与 ch 同值）
        const uint8_t* bi = reinterpret_cast<const uint8_t*>(&bits);
        wav.insert(wav.end(), bi, bi + 2);
        wav.insert(wav.end(), {'d', 'a', 't', 'a', 2, 0, 0, 0, 0, 0});
        vt::write_file(dir.path("a.wav"), wav);
        vio::read_wav_file(dir.path("a.wav"));
    } else if (name == "wav-open-missing") {
        vio::read_wav_file(dir.path("nonexistent.wav"));
    } else if (name == "json-trailing") {
        vio::MiniJsonParser("{\"a\": 1} x").parse();
    } else if (name == "json-unterminated") {
        vio::MiniJsonParser("{\"a\": ").parse();
    } else if (name == "compare-size-mismatch") {
        vio::compare({1.0f, 2.0f}, {1.0f});
    } else if (name == "cosine-size-mismatch") {
        vio::cosine({}, {});
    } else {
        std::fprintf(stderr, "unknown die case %s\n", name.c_str());
        return 3;
    }
    std::fprintf(stderr, "die case %s did not exit\n", name.c_str());
    return 2;
}

// =============================================================================
// 正常路径
// =============================================================================

void npy_c_and_f_order() {
    vt::TempDir dir("io-utils-");
    // C 序 [2,3]：flat = i*3 + j；F 序：flat = i + 2*j
    const std::vector<float> c{1, 2, 3, 4, 5, 6}, f{1, 4, 2, 5, 3, 6};
    vt::write_npz(dir.path("c.npz"), {{"c", vt::npy_f32({2, 3}, false, c)}, {"f", vt::npy_f32({2, 3}, true, f)}});
    const vio::NpyArray a = vio::read_npz_array(dir.path("c.npz"), "c");
    vt::expect(!a.fortran_order && a.shape == std::vector<int64_t>({2, 3}) && a.descr == "<f4", "C 序头");
    vt::expect_vector(a.data, c, "C 序数据原样读入");
    vt::expect_eq(a.numel(), static_cast<size_t>(6), "numel");
    vt::expect_eq(a.dim(0), static_cast<int64_t>(2), "dim(0)");
    vt::expect_eq(a.dim(5), static_cast<int64_t>(1), "越界 dim 取 1");
    const vio::NpyArray b = vio::read_npz_array(dir.path("c.npz"), "f.npy");  // 带后缀亦可
    vt::expect(b.fortran_order, "F 序标志");
    vt::expect_vector(b.data, f, "F 序数据按存储顺序读入");
    // 成员缺失 → 空
    vt::expect(vio::read_npz_array(dir.path("c.npz"), "missing").empty(), "缺失成员为空");
}

void dtype_conversions() {
    vt::TempDir dir("io-utils-");
    vt::write_npz(dir.path("d.npz"), {{"f64", vt::npy_f64({3}, false, {0.5, -2.25, 1e10})},
                                      {"i4", vt::npy_i32({3}, false, {7, -8, 16777215})},
                                      {"i8", vt::npy_i64({2}, false, {0, 1234567})}});
    vt::expect_vector(vio::read_npz_array(dir.path("d.npz"), "f64").data, std::vector<float>{0.5f, -2.25f, 1e10f},
                      "f64 → f32");
    vt::expect_vector(vio::read_npz_array(dir.path("d.npz"), "i4").data, std::vector<float>{7, -8, 16777215},
                      "i32 → f32");
    vt::expect_vector(vio::read_npz_array(dir.path("d.npz"), "i8").data, std::vector<float>{0, 1234567}, "i64 → f32");
    // 标量 shape "()" 按 [1]
    vt::write_npz(dir.path("s.npz"), {{"x", vt::npy_bytes("<f4", false, {}, vt::raw_bytes(std::vector<float>{2.5f}))}});
    const vio::NpyArray s = vio::read_npz_array(dir.path("s.npz"), "x");
    vt::expect(s.shape == std::vector<int64_t>({1}) && s.data.size() == 1 && s.data[0] == 2.5f, "标量 shape 按 [1]");
}

void layout_conversions() {
    // [1, C=2, T=3]：C 序 flat = c*T + t；F 序 flat = c + t*C
    const std::vector<float> cdata{1, 2, 3, 4, 5, 6}, fdata{1, 4, 2, 5, 3, 6};
    vio::NpyArray a, b;
    a.shape = {1, 2, 3};
    a.data = cdata;
    b.shape = {1, 2, 3};
    b.fortran_order = true;
    b.data = fdata;
    const std::vector<float> want{1, 4, 2, 5, 3, 6};  // ct：flat[c + t*C]
    vt::expect_vector(vio::npy_to_2d_ct(a, 2, 3), want, "C 序 → ct");
    vt::expect_vector(vio::npy_to_2d_ct(b, 2, 3), want, "F 序 → ct 同一结果");
    vt::expect_vector(vio::npy_channels_to_latent(a, 2), std::vector<float>{1, 2, 3, 4, 5, 6}, "C 序 → [C,T] 行主序");
    vt::expect_vector(vio::npy_channels_to_latent(b, 2), std::vector<float>{1, 2, 3, 4, 5, 6}, "F 序 → 同一结果");
    vio::NpyArray h;
    h.shape = {1, 4};
    h.data = {9, 8, 7, 6};
    vt::expect_vector(vio::npy_to_1d(h, 4), std::vector<float>{9, 8, 7, 6}, "npy_to_1d");
    vt::expect_vector(vio::npy_rowmajor_as_ct(h, 1, 4), std::vector<float>{9, 8, 7, 6}, "rowmajor_as_ct");
}

// 解析 PCM16 WAV 头部字段
struct WavHeader {
    uint32_t riff_size, fmt_size, sample_rate, byte_rate, data_size;
    uint16_t audio_format, channels, block_align, bits;
};

WavHeader parse_header(const std::vector<uint8_t>& w) {
    auto u16 = [&](size_t o) { return static_cast<uint16_t>(w[o] | (w[o + 1] << 8)); };
    auto u32 = [&](size_t o) {
        return w[o] | (w[o + 1] << 8) | (w[o + 2] << 16) | (static_cast<uint32_t>(w[o + 3]) << 24);
    };
    vt::expect(std::string(w.begin(), w.begin() + 4) == "RIFF" && std::string(w.begin() + 8, w.begin() + 12) == "WAVE",
               "RIFF/WAVE");
    vt::expect(
        std::string(w.begin() + 12, w.begin() + 16) == "fmt " && std::string(w.begin() + 36, w.begin() + 40) == "data",
        "fmt/data 块");
    return {u32(4), u32(16), u32(24), u32(28), u32(40), u16(20), u16(22), u16(32), u16(34)};
}

void wav_pcm16_roundtrip() {
    vt::TempDir dir("io-utils-");
    std::vector<float> audio;
    for (int i = 0; i < 1000; ++i) audio.push_back(0.5f * std::sin(2.0f * 3.14159265f * 440.0f * i / 44100.0f));
    audio.push_back(2.0f);   // 钳位到 32767
    audio.push_back(-2.0f);  // 钳位到 -32767
    audio.push_back(0.0f);
    vio::write_wav_pcm16(dir.path("a.wav"), audio, 44100);
    std::ifstream in(dir.path("a.wav"), std::ios::binary);
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), {});
    const WavHeader h = parse_header(bytes);
    vt::expect_eq(h.riff_size, 36 + 2 * audio.size(), "RIFF 大小 = 36 + 数据");
    vt::expect_eq(h.fmt_size, 16u, "fmt 块 16 字节");
    vt::expect_eq(h.audio_format, 1, "PCM");
    vt::expect_eq(h.channels, 1, "单声道");
    vt::expect_eq(h.sample_rate, 44100u, "采样率");
    vt::expect_eq(h.byte_rate, 44100u * 2, "字节率");
    vt::expect_eq(h.block_align, 2, "块对齐");
    vt::expect_eq(h.bits, 16, "16 位");
    vt::expect_eq(h.data_size, 2 * audio.size(), "有效数据长度 = 2×采样数");
    vt::expect_eq(bytes.size(), 44 + 2 * audio.size(), "文件总长");
    const vio::WavData r = vio::read_wav_file(dir.path("a.wav"));
    vt::expect_eq(r.sample_rate, 44100, "读回采样率");
    vt::expect_eq(r.channels, 1, "读回声道");
    vt::expect_eq(r.samples.size(), audio.size(), "读回采样数");
    for (size_t i = 0; i < audio.size(); ++i) {
        const float clamped = std::max(-1.0f, std::min(1.0f, audio[i]));
        vt::expect_near(r.samples[i], clamped, 1.0f / 32767.0f + 1e-6f, "PCM16 量化误差 ≤ 1 LSB");
    }
    vt::expect_eq(r.samples[audio.size() - 3], 32767 / 32768.0f, "正钳位");
    vt::expect_eq(r.samples[audio.size() - 2], -32767 / 32768.0f, "负钳位");
    vt::expect_eq(r.samples.back(), 0.0f, "零样本");
    // 子目录自动创建
    vio::write_wav_pcm16(dir.path("sub/out.wav"), std::vector<float>{0.25f}, 16000);
    vt::expect_eq(vio::read_wav_file(dir.path("sub/out.wav")).sample_rate, 16000, "子目录写出");
}

void wav_other_formats() {
    vt::TempDir dir("io-utils-");
    // 32 位 float（format 3）与 24 位 PCM
    auto build = [&](uint16_t fmt, uint16_t bits, const std::vector<uint8_t>& data) {
        std::vector<uint8_t> w{'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ', 16, 0, 0, 0};
        auto put16 = [&w](uint16_t v) {
            w.push_back(v);
            w.push_back(v >> 8);
        };
        auto put32 = [&w](uint32_t v) {
            for (int i = 0; i < 4; ++i) w.push_back(static_cast<uint8_t>(v >> (8 * i)));
        };
        put16(fmt);
        put16(1);
        put32(16000);
        put32(16000 * bits / 8);
        put16(bits / 8);
        put16(bits);
        const char tag[4] = {'d', 'a', 't', 'a'};
        w.insert(w.end(), tag, tag + 4);
        put32(static_cast<uint32_t>(data.size()));
        w.insert(w.end(), data.begin(), data.end());
        const uint32_t riff = static_cast<uint32_t>(w.size() - 8);
        for (int i = 0; i < 4; ++i) w[static_cast<size_t>(4 + i)] = static_cast<uint8_t>(riff >> (8 * i));
        return w;
    };
    const float f0 = 0.75f, f1 = -0.5f;
    std::vector<uint8_t> fdata(reinterpret_cast<const uint8_t*>(&f0), reinterpret_cast<const uint8_t*>(&f0) + 4);
    fdata.insert(fdata.end(), reinterpret_cast<const uint8_t*>(&f1), reinterpret_cast<const uint8_t*>(&f1) + 4);
    vt::write_file(dir.path("f32.wav"), build(3, 32, fdata));
    const vio::WavData rf = vio::read_wav_file(dir.path("f32.wav"));
    vt::expect_vector(rf.samples, std::vector<float>{0.75f, -0.5f}, "float32 WAV");
    // 24 位：0.5 = 4194304 = 0x400000；-1 = -8388608 = 0x800000（符号扩展）
    vt::write_file(dir.path("i24.wav"), build(1, 24, {0x00, 0x00, 0x40, 0x00, 0x00, 0x80}));
    const vio::WavData r24 = vio::read_wav_file(dir.path("i24.wav"));
    vt::expect_near(r24.samples[0], 0.5f, 1e-6f, "24 位 0.5");
    vt::expect_near(r24.samples[1], -1.0f, 1e-6f, "24 位 -1 符号扩展");
    // 额外块（LIST）须被跳过；奇数块补齐字节
    {
        std::vector<uint8_t> w = build(1, 16, {0x00, 0x40, 0x00, 0xC0});  // 0.5, -0.5
        // 在 fmt 与 data 之间插入 LIST 块（5 字节 → 补齐 1 字节）
        std::vector<uint8_t> list{'L', 'I', 'S', 'T', 5, 0, 0, 0, 1, 2, 3, 4, 5, 0};
        w.insert(w.begin() + 36, list.begin(), list.end());
        vt::write_file(dir.path("list.wav"), w);
        const vio::WavData rl = vio::read_wav_file(dir.path("list.wav"));
        vt::expect_vector(rl.samples, std::vector<float>{0.5f, -0.5f}, "跳过额外块");
    }
    // 数据块字节数不是帧整数倍时向下取整（有效帧数）
    vt::write_file(dir.path("odd.wav"), build(1, 16, {0x00, 0x40, 0x00, 0xC0, 0x00}));
    vt::expect_eq(vio::read_wav_file(dir.path("odd.wav")).samples.size(), static_cast<size_t>(2), "奇数字节数向下取整");
}

void json_parse() {
    const std::string src =
        R"({"text": "你好 \"世界\"", "n": -1.5e2, "flag": true, "none": null, "arr": [1, "two", {"k": 3}], "empty": {}})";
    const vio::JsonValue v = vio::MiniJsonParser(src).parse();
    vt::expect(v.find("text") && v.find("text")->string == "你好 \"世界\"", "字符串转义");
    vt::expect(v.find("n") && v.find("n")->number == -150.0, "科学计数法");
    vt::expect(v.find("flag") && v.find("flag")->boolean, "true");
    vt::expect(v.find("none") && v.find("none")->type == vio::JsonValue::Type::Null, "null");
    vt::expect(v.find("arr") && v.find("arr")->array.size() == 3 && v.find("arr")->array[2].find("k")->number == 3.0,
               "数组与嵌套");
    vt::expect(v.find("empty") && v.find("empty")->object.empty(), "空对象");
    vt::expect(v.find("missing") == nullptr, "缺失键");
    // 空容器须紧贴括号（Python json.dump 口径）；"[ ]" 的内部空白不支持，属解析器既定范围
    vt::expect(vio::MiniJsonParser("[]").parse().array.empty(), "空数组");
    vt::expect(vio::MiniJsonParser("  {}  ").parse().object.empty(), "空对象（外侧空白）");
    vt::expect(vio::MiniJsonParser("  {\"u\": \"\\u4f60\\u597d\"}").parse().find("u")->string == "你好",
               "\\u 转义为 UTF-8");
    // 文件读取
    vt::TempDir dir("io-utils-");
    vt::write_file(dir.path("m.json"), std::vector<uint8_t>(src.begin(), src.end()));
    const vio::JsonValue f = vio::parse_json_file(dir.path("m.json"));
    vt::expect(f.find("n")->number == -150.0, "parse_json_file");
    vt::expect(vio::read_text_file(dir.path("m.json")) == src, "read_text_file");
}

void diff_stats() {
    const vio::DiffStats d = vio::compare({1.0f, 2.0f, 3.0f}, {1.0f, 2.0f, 3.0f});
    vt::expect(d.max_abs == 0.0f && d.n == 3, "compare 相同");
    vt::expect(std::fabs(vio::pearson(d) - 1.0f) < 1e-6f, "pearson 相同 = 1");
    const vio::DiffStats e = vio::compare({1.0f, 2.0f, 3.0f}, {2.0f, 2.0f, 2.0f});
    vt::expect(e.max_abs == 1.0f, "max|Δ|");
    vio::DiffStats m = d;
    m.merge(e);
    vt::expect(m.n == 6 && m.max_abs == 1.0f, "merge");
    vt::expect(std::fabs(vio::cosine({1.0f, 0.0f}, {1.0f, 0.0f}) - 1.0f) < 1e-6f, "cosine 同向");
    vt::expect(std::fabs(vio::cosine({1.0f, 0.0f}, {0.0f, 1.0f})) < 1e-6f, "cosine 正交");
    vt::expect(vio::pearson(vio::DiffStats{}) == 1.0f, "空统计 pearson = 1");
}

// 终止进程的错误路径：子进程退出码 1 且 stderr 含诊断
void die_paths() {
    struct Case {
        const char* name;
        const char* expect;
    };
    for (const auto& c :
         {Case{"npz-too-small", "npz too small"}, Case{"npz-no-eocd", "npz has no EOCD"},
          Case{"npz-compressed", "npz member is compressed"}, Case{"npz-not-npy", "npz member is not npy"},
          Case{"npy-data-truncated", "npy data out of range"}, Case{"npy-unsupported-dtype", "unsupported npy dtype"},
          Case{"npy-int64-out-of-range", "out of float-exact range"}, Case{"npy-header-missing", "npy header missing"},
          Case{"npy-open-missing", "Failed to open npz"}, Case{"ct-channel-mismatch", "channel mismatch"},
          Case{"ct-patch-mismatch", "patch_size 不符"}, Case{"wav-invalid-header", "Invalid WAV header"},
          Case{"wav-incomplete", "Incomplete WAV"}, Case{"wav-unsupported-format", "Unsupported WAV format"},
          Case{"wav-open-missing", "Failed to open WAV"}, Case{"json-trailing", "trailing content"},
          Case{"json-unterminated", "unexpected end of input"}, Case{"compare-size-mismatch", "size mismatch"},
          Case{"cosine-size-mismatch", "size mismatch"}}) {
        vt::expect(vt::expect_die(c.name, c.expect), std::string("die 路径 ") + c.name);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--die-case") return die_case(argv[2]);
    return vt::run("io-utils", {{"NPY C/F 顺序与成员", npy_c_and_f_order},
                                {"dtype 转换", dtype_conversions},
                                {"布局转换", layout_conversions},
                                {"PCM16 WAV 头与往返", wav_pcm16_roundtrip},
                                {"float32 / 24 位 / 额外块 WAV", wav_other_formats},
                                {"JSON 解析", json_parse},
                                {"对拍统计", diff_stats},
                                {"终止进程的错误路径（子进程）", die_paths}});
}
