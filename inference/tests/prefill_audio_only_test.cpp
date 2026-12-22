#include "voxcpm/prefill.h"
#include "voxcpm/seq-qc.h"
using namespace voxcpm;
int main() {
    if (audio_suffix({1, 0}, {0, 1}, {1e-8f, 0}, 1).count != 1 || text_feature_zero(-2e-6f)) return 10;
    for (int t : {1, 2, 22, 58, 141, 290}) {
        for (int begin = 0; begin <= t; ++begin) {
            std::vector<float> text(t), mask(t, 1), feat(256 * t);
            for (int i = 0; i < begin; ++i) {
                text[i] = 1;
                mask[i] = 0;
            }
            auto a = audio_suffix(text, mask, feat, 256);
            if (a.begin != begin || a.count != t - begin) return 1;
            if (begin) {
                feat[0] = 1;
                if (audio_suffix(text, mask, feat, 256).count) return 2;
            }
        }
    }
    if (audio_suffix({0, 1, 0}, {1, 0, 1}, {0, 0, 0}, 1).count || audio_suffix({0}, {0}, {0}, 1).count ||
        audio_suffix({.5}, {.5}, {0}, 1).count || audio_suffix({0}, {1}, {}, 1).count)
        return 3;
    FeatEncoderConfig cfg;
    if (seq_layer_paired(cfg, 141, 3) || seq_layer_paired(cfg, 58, 3) || !seq_layer_paired(cfg, 110, 3) ||
        !seq_layer_paired(cfg, 290, 3))
        return 4;
    for (int n : {10, 14, 16}) {
        const SeqChunks chunks(128, n, 3);
        if (chunks.paired(0, 0) || chunks.paired(85, 0) || !chunks.paired(86, 0)) return 5;
        if (seq_layer_paired(cfg, n, 3) || !seq_layer_paired(cfg, n, 2) || !seq_all_paired(1024, n, 3) ||
            seq_suffix_matches(128, 110, n, 3))
            return 6;
    }
    if (!seq_suffix_matches(128, 290, 110, 3) || !seq_suffix_matches(128, 510, 110, 3) ||
        seq_suffix_matches(128, 705, 110, 3) || !seq_suffix_matches(128, 705, 115, 3) || seq_all_paired(128, 4, 2))
        return 7;
    return 0;
}
