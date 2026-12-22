#pragma once
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace voxcpm {
// 与 scripts/qc_env.sh 共用枚举。PREFILL_DUMP 是 L2 本地输出路径，不是设备运行模式。
inline const char* p0_option(const char* key) {
    constexpr struct {
        std::string_view name, choices;
    } options[] = {
#define P0(name, choices) {"VOXCPM_" #name, choices},
#include "p0-options.def"
#undef P0
    };
    const char* value = std::getenv(key);
    if (!value || !*value) return "off";
    for (auto option : options) {
        if (option.name != key) continue;
        auto choices = option.choices;
        while (!choices.empty()) {
            auto end = choices.find('|');
            if (choices.substr(0, end) == value) return value;
            if (end == std::string_view::npos) break;
            choices.remove_prefix(end + 1);
        }
        break;
    }
    std::fprintf(stderr, "[P0] %s=%s 无效\n", key, value);
    std::exit(EXIT_FAILURE);
}
inline bool p0_enabled(const char* key) {
    return std::string_view(p0_option(key)) == "on";
}
}  // namespace voxcpm
