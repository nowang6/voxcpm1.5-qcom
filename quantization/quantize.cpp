// VoxCPM1.5 统一 GGUF 量化入口。精度策略见 src/quant_policy.cpp。

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "quant_kernel.h"
#include "quant_policy.h"
#include "tensor_layout.h"
#include "voxcpm/common.h"

namespace voxcpm {

using quant_kernel::convert_f32_to_type;
using quant_kernel::convert_tensor_to_f32;
using quant_kernel::quantize_rows_parallel;
using quant_policy::decide_tensor;
using quant_policy::f16_prefixes;
using quant_policy::fail;
using quant_policy::is_supported_output_type;
using quant_policy::QuantizeOptions;
using quant_policy::TensorDecision;
using tensor_layout::build_quantization_plan;
using tensor_layout::has_prefix;
using tensor_layout::is_float_tensor_type;
using tensor_layout::layout_nelements;
using tensor_layout::make_output_tensor_metadata;
using tensor_layout::make_tensor_layout;
using tensor_layout::QuantizationPlan;
using tensor_layout::should_passthrough_tensor_type;
using tensor_layout::TensorLayout;

// 量化统计
struct QuantizeStats {
    size_t input_bytes = 0;
    size_t output_bytes = 0;
    int total_tensors = 0;
    int quantized_tensors = 0;
    int preserved_tensors = 0;
    int skipped_for_policy = 0;
    int skipped_for_shape = 0;
    int audio_vae_tensors = 0;
    int audio_vae_quantized_tensors = 0;
    int audio_vae_f16_tensors = 0;
    int audio_vae_preserved_tensors = 0;
    std::vector<size_t> output_type_counts = std::vector<size_t>(GGML_TYPE_COUNT, 0);
};

namespace {

void print_usage(const char* argv0) {
    std::cerr << "Usage:\n"
              << "  " << argv0 << " --input MODEL-fp16.gguf --output MODEL-q4_0.gguf [options]\n\n"
              << "Options:\n"
              << "  --input PATH\n"
              << "  --output PATH\n"
              << "  --type {q8_0|q4_0} (default: q4_0)\n"
              << "  --threads INT (default: 4)\n"
              << "  --keep-f16 GROUPS (q4_0 实验，逗号分隔 dit,fsq,enc-proj,base-N,base-N-{q,k,v,o,gate,up,down}，N 从 "
                 "0 起)\n"
              << "  --dry-run\n";
}

// --type 不区分大小写。
bool parse_base_type(const std::string& raw, ggml_ftype* file_type) {
    std::string value = raw;
    for (char& ch : value) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (value == "q8_0" || value == "q8") {
        *file_type = GGML_FTYPE_MOSTLY_Q8_0;
        return true;
    }
    if (value == "q4_0" || value == "q4") {
        *file_type = GGML_FTYPE_MOSTLY_Q4_0;
        return true;
    }
    return false;
}

int parse_unsigned_option(const std::string& value, const char* option) {
    int number = 0;
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, number);
    if (result.ec != std::errc{} || result.ptr != end || value.front() == '-') {
        fail(std::string("invalid integer for ") + option + ": " + value);
    }
    return number;
}

QuantizeOptions parse_args(int argc, char** argv) {
    QuantizeOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto require_value = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                fail(std::string("Missing value for ") + name);
            }
            return argv[++i];
        };

        if (arg == "--input") {
            options.input_path = require_value("--input");
        } else if (arg == "--output") {
            options.output_path = require_value("--output");
        } else if (arg == "--type") {
            if (!parse_base_type(require_value("--type"), &options.file_type)) {
                fail("--type must be one of: q8_0, q4_0");
            }
        } else if (arg == "--keep-f16") {
            if (!options.keep_f16.empty()) fail("--keep-f16 must be specified only once");
            options.keep_f16 = require_value("--keep-f16");
            if (options.keep_f16.empty() || options.keep_f16.back() == ',') fail("empty --keep-f16 group");
        } else if (arg == "--threads") {
            options.n_threads = parse_unsigned_option(require_value("--threads"), "--threads");
        } else if (arg == "--dry-run") {
            options.dry_run = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            fail("Unknown argument: " + arg);
        }
    }

    if (options.input_path.empty()) {
        fail("--input is required");
    }
    if (options.output_path.empty() && !options.dry_run) {
        fail("--output is required unless --dry-run is used");
    }
    if (!options.keep_f16.empty() && options.file_type != GGML_FTYPE_MOSTLY_Q4_0) {
        fail("--keep-f16 requires q4_0");
    }
    if (options.n_threads < 1) {
        fail("--threads must be >= 1");
    }

    const std::filesystem::path input_path(options.input_path);
    if (!std::filesystem::exists(input_path) || !std::filesystem::is_regular_file(input_path)) {
        fail("--input must point to an existing GGUF file");
    }
    return options;
}

const char* ggml_type_name_safe(ggml_type type) {
    if (type < 0 || type >= GGML_TYPE_COUNT) {
        return "UNKNOWN";
    }
    return ggml_type_name(type);
}

void print_stats(const QuantizeStats& stats) {
    const auto print_size_mb = [](size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "tensors: total=" << stats.total_tensors << ", quantized=" << stats.quantized_tensors
              << ", preserved=" << stats.preserved_tensors << "\n";
    std::cout << "audio_vae detail: total=" << stats.audio_vae_tensors
              << ", quantized=" << stats.audio_vae_quantized_tensors << ", f16=" << stats.audio_vae_f16_tensors
              << ", preserved=" << stats.audio_vae_preserved_tensors << "\n";
    std::cout << "preserved detail: audio_vae=" << stats.audio_vae_preserved_tensors
              << ", policy=" << stats.skipped_for_policy << ", shape=" << stats.skipped_for_shape << "\n";
    std::cout << "size: input=" << print_size_mb(stats.input_bytes)
              << " MiB, output=" << print_size_mb(stats.output_bytes) << " MiB\n";

    std::cout << "output tensor types:\n";
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const size_t count = stats.output_type_counts[static_cast<size_t>(i)];
        if (count == 0) {
            continue;
        }
        std::cout << "  " << ggml_type_name(static_cast<ggml_type>(i)) << ": " << count << "\n";
    }
}

// 同类型同布局走纯拷贝；否则转 f32 后按目标类型写 F32/F16，或按布局行宽并行量化
bool copy_or_convert_tensor_data(const ggml_tensor* tensor, const std::string& name, ggml_type dst_type,
                                 const TensorLayout& layout, int n_threads, std::vector<uint8_t>* dst) {
    if (!tensor || !dst) {
        return false;
    }

    const TensorLayout src_layout = make_tensor_layout(tensor);
    const bool same_layout = src_layout.n_dims == layout.n_dims && src_layout.ne == layout.ne;

    // 透传也要检查浮点输入。仅在校验失败时展开原始数据以报告首个异常位置。
    const bool passthrough = dst_type == tensor->type && same_layout;
    const auto check_finite = [&](const std::vector<float>& values) {
        const auto bad = std::find_if_not(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
        if (bad != values.end()) {
            throw Error(ErrorCode::InvalidFormat,
                        "non-finite weight in " + name + " at index " + std::to_string(bad - values.begin()));
        }
    };
    if (passthrough) {
        if (is_float_tensor_type(tensor->type) &&
            !ggml_validate_row_data(tensor->type, tensor->data, ggml_nbytes(tensor))) {
            std::vector<float> values;
            if (convert_tensor_to_f32(tensor, &values)) check_finite(values);
            return false;
        }
        dst->resize(ggml_nbytes(tensor));
        std::memcpy(dst->data(), tensor->data, dst->size());
        return true;
    }

    std::vector<float> src_f32;
    if (!convert_tensor_to_f32(tensor, &src_f32)) {
        return false;
    }

    if (dst_type == GGML_TYPE_F32 || dst_type == GGML_TYPE_F16 || dst_type == GGML_TYPE_BF16) {
        check_finite(src_f32);
        return convert_f32_to_type(src_f32, dst_type, dst) &&
               ggml_validate_row_data(dst_type, dst->data(), dst->size());
    }

    if (layout.n_dims < 2) {
        return false;
    }

    const int64_t n_per_row = layout.ne[0];
    const int64_t n_rows = layout_nelements(layout) / std::max<int64_t>(1, n_per_row);
    if (!quantize_rows_parallel(dst_type, src_f32, n_rows, n_per_row, n_threads, dst)) {
        check_finite(src_f32);
        return false;
    }
    return true;
}

void fill_stats_for_input_tensor(const ggml_tensor* tensor, QuantizeStats* stats) {
    if (!stats || !tensor) {
        return;
    }
    stats->input_bytes += ggml_nbytes(tensor);
    stats->total_tensors += 1;
}

void fill_stats_for_output_tensor(const std::string& name, bool quantized, bool policy_preserved, bool shape_preserved,
                                  ggml_type output_type, size_t output_bytes, QuantizeStats* stats) {
    if (!stats) {
        return;
    }
    if (output_type >= 0 && output_type < GGML_TYPE_COUNT) {
        stats->output_type_counts[static_cast<size_t>(output_type)] += 1;
    }
    stats->output_bytes += output_bytes;
    if (quantized) {
        stats->quantized_tensors += 1;
    } else {
        stats->preserved_tensors += 1;
    }
    if (policy_preserved) {
        stats->skipped_for_policy += 1;
    }
    if (shape_preserved) {
        stats->skipped_for_shape += 1;
    }
    if (has_prefix(name, "audio_vae.")) {
        stats->audio_vae_tensors += 1;
        if (quantized && ggml_is_quantized(output_type)) {
            stats->audio_vae_quantized_tensors += 1;
        } else if (output_type == GGML_TYPE_F16) {
            stats->audio_vae_f16_tensors += 1;
        } else {
            stats->audio_vae_preserved_tensors += 1;
        }
    }
}

}  // namespace

// =============================================================================
// Top-level: quantize_gguf
// =============================================================================

bool quantize_gguf(const QuantizeOptions& options, QuantizeStats* stats) {
    if (options.input_path.empty()) {
        throw Error(ErrorCode::InvalidArgument, "quantize_gguf requires input_path");
    }
    if (!options.dry_run && options.output_path.empty()) {
        throw Error(ErrorCode::InvalidArgument, "quantize_gguf requires output_path unless dry_run is enabled");
    }
    if (options.n_threads < 1) {
        throw Error(ErrorCode::InvalidArgument, "quantize_gguf requires n_threads >= 1");
    }
    if (!is_supported_output_type(options.file_type)) {
        throw Error(ErrorCode::InvalidArgument, "unsupported quantization type for VoxCPM (only Q4_0 / Q8_0 in CLI)");
    }

    QuantizeStats local_stats;
    ggml_context* ggml_ctx_raw = nullptr;
    gguf_init_params params = {
        .no_alloc = false,
        .ctx = &ggml_ctx_raw,
    };

    UniqueGGUFContext gguf_ctx(gguf_init_from_file(options.input_path.c_str(), params));
    UniqueContext ggml_ctx(ggml_ctx_raw);
    if (!gguf_ctx || !ggml_ctx) {
        throw Error(ErrorCode::InvalidFormat, "failed to load GGUF input model");
    }

    const QuantizationPlan plan = build_quantization_plan(gguf_ctx.get());

    UniqueGGUFContext gguf_out(gguf_init_empty());
    if (!gguf_out) {
        throw Error(ErrorCode::OutOfMemory, "failed to allocate output GGUF context");
    }

    gguf_set_kv(gguf_out.get(), gguf_ctx.get());
    gguf_set_val_u32(gguf_out.get(), "general.quantization_version", GGML_QNT_VERSION);
    gguf_set_val_u32(gguf_out.get(), "general.file_type", static_cast<uint32_t>(options.file_type));
    const auto prefixes = f16_prefixes(options.keep_f16, plan);
    if (!prefixes.empty()) {
        gguf_set_val_str(gguf_out.get(), "quantize.keep_f16", options.keep_f16.c_str());
        std::cout << "keep_f16: " << options.keep_f16 << "\n";
    }

    // gguf_set_tensor_data 只保存指针，缓冲区须存活到文件写完。
    std::vector<std::vector<uint8_t>> owned_buffers;
    owned_buffers.reserve(static_cast<size_t>(gguf_get_n_tensors(gguf_ctx.get())));

    const int64_t n_tensors = gguf_get_n_tensors(gguf_ctx.get());
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char* tensor_name = gguf_get_tensor_name(gguf_ctx.get(), i);
        ggml_tensor* tensor = ggml_get_tensor(ggml_ctx.get(), tensor_name);
        if (!tensor) {
            throw Error(ErrorCode::InvalidFormat, "GGUF tensor missing from ggml context: " + std::string(tensor_name));
        }

        fill_stats_for_input_tensor(tensor, &local_stats);
        const std::string name(tensor_name);
        const bool passthrough_type = should_passthrough_tensor_type(tensor->type);
        if (!passthrough_type && !is_float_tensor_type(tensor->type)) {
            throw Error(
                ErrorCode::InvalidArgument,
                "quantize_gguf only accepts floating-point input tensors or passthrough integer metadata; found " +
                    std::string(ggml_type_name_safe(tensor->type)) + " in " + tensor_name);
        }
        const TensorDecision decision = decide_tensor(tensor, name, options, prefixes);
        const ggml_type output_type = decision.output_type;
        const TensorLayout& output_layout = decision.output_layout;

        const ggml_tensor output_tensor = make_output_tensor_metadata(tensor, output_type, output_layout);
        gguf_add_tensor(gguf_out.get(), &output_tensor);

        auto& buffer = owned_buffers.emplace_back();
        if (!copy_or_convert_tensor_data(tensor, name, output_type, output_layout, options.n_threads, &buffer)) {
            throw Error(ErrorCode::InvalidFormat, "failed to convert tensor data for " + name);
        }
        gguf_set_tensor_data(gguf_out.get(), tensor_name, buffer.data());

        fill_stats_for_output_tensor(name, decision.quantized, decision.policy_preserved, decision.shape_preserved,
                                     output_type, buffer.size(), &local_stats);
    }

    if (!options.dry_run) {
        if (!gguf_write_to_file(gguf_out.get(), options.output_path.c_str(), false)) {
            throw Error(ErrorCode::BackendError, "failed to write quantized GGUF file");
        }
    }

    if (stats) {
        *stats = std::move(local_stats);
    }
    return true;
}

}  // namespace voxcpm

int main(int argc, char** argv) {
    try {
        const auto options = voxcpm::parse_args(argc, argv);

        voxcpm::QuantizeStats stats;
        voxcpm::quantize_gguf(options, &stats);

        std::cout << (options.dry_run ? "Dry run completed" : "Quantization completed") << " (file_type "
                  << static_cast<int>(options.file_type) << ")\n";
        voxcpm::print_stats(stats);

        if (!options.dry_run) {
            std::cout << "output: " << options.output_path << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "quantize: " << e.what() << "\n";
        return 1;
    }
}
