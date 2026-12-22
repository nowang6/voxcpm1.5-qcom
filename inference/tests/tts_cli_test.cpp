#include "../tts/tts_cli.h"

#include "../src/dit-qc.h"
#include "voxcpm/seq-qc.h"

// parse_args 只检查路径存在，复用测试程序自身即可，无需模型和音色资产。
int main(int, char** argv) {
    char model[] = "--model", tok[] = "--tokenizer", feat[] = "--prompt-feat";
    char x0[] = "--x0-dir", enable[] = "--enable-time-stretch", disable[] = "--disable-time-stretch";
    char* args[] = {argv[0], model, argv[0], tok, argv[0], feat, argv[0], x0, argv[0], enable, disable};
    const auto live = parse_args(7, args);
    if (live.backend_name != "cpu" || live.threads != 3 || live.parallel_vae) return 7;
    if (live.timesteps != 10 || !live.enable_time_stretch || live.tempo != 0.85f) return 1;
    if (parse_args(9, args).enable_time_stretch || !parse_args(10, args).enable_time_stretch ||
        parse_args(11, args).enable_time_stretch)
        return 2;

    unsetenv("VOXCPM_DIT_QC");
    unsetenv("VOXCPM_DIT_QC_SCOPE");
    unsetenv("VOXCPM_PREFILL_QC");
    unsetenv("VOXCPM_DIT_FMLAL");
    apply_tts_qc_defaults(live.model_path);
    if (std::string(std::getenv("VOXCPM_DIT_QC")) != "cpu_q4" ||
        std::string(std::getenv("VOXCPM_DIT_QC_SCOPE")) != "mlp" || !voxcpm::seq_qc_spec_from_env().enable)
        return 3;
    if (!voxcpm::dit_preserve_precision(true, std::string(std::getenv("VOXCPM_DIT_QC")) == "cpu_q4",
                                        std::getenv("VOXCPM_DIT_QC_SCOPE")) ||
        std::getenv("VOXCPM_DIT_FMLAL"))
        return 8;

    setenv("VOXCPM_DIT_QC", "off", 1);
    setenv("VOXCPM_PREFILL_QC", "off", 1);
    setenv("VOXCPM_LM_QC", "off", 1);
    apply_tts_qc_defaults(live.model_path);
    if (std::string(std::getenv("VOXCPM_DIT_QC")) != "off" || voxcpm::seq_qc_spec_from_env().enable ||
        voxcpm::lm_qc_spec_from_env().enable)
        return 4;
    setenv("VOXCPM_DIT_QC_SCOPE", "", 1);
    apply_tts_qc_defaults(live.model_path);
    if (std::string(std::getenv("VOXCPM_DIT_QC_SCOPE")) != "mlp") return 5;
    setenv("VOXCPM_DIT_QC_SCOPE", "all", 1);
    apply_tts_qc_defaults(live.model_path);
    if (std::string(std::getenv("VOXCPM_DIT_QC_SCOPE")) != "all") return 6;
    unsetenv("VOXCPM_DIT_QC");
    unsetenv("VOXCPM_PREFILL_QC");
    unsetenv("VOXCPM_LM_QC");
    apply_tts_qc_defaults(std::filesystem::path(Options{}.model_path).filename());
    if (std::string(std::getenv("VOXCPM_DIT_QC")) != "off" || voxcpm::seq_qc_spec_from_env().enable ||
        voxcpm::lm_qc_spec_from_env().enable)
        return 9;
    return 0;
}
