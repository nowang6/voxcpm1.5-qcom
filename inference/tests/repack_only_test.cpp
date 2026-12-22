#include <cstdlib>

#include "../src/vae-repack.h"
#include "voxcpm/backend.h"
#include "voxcpm/context.h"
#include "voxcpm/seq-qc.h"
using namespace voxcpm;
int main() {
    setenv("VOXCPM_PREFILL_QC", "repack_only", 1);
    setenv("VOXCPM_PREFILL_QC_SCOPE", "mlp", 1);
    setenv("VOXCPM_PREFILL_QC_LAYERS", "1,12", 1);
    auto spec = seq_qc_spec_from_env();
    if (!spec.enable || !spec.repack_only || spec.scope != "mlp" || seq_qc_layer_selected(spec.layers, 2)) return 1;
    VoxCPMBackend backend(1);
    VoxCPMContext weights(ContextType::Graph, 64, 64);
    ggml_tensor* shadow[6] = {};
    std::vector<SeqQCSlot> slots;
    for (int i = 0; i < 6; ++i) {
        auto* src = weights.new_tensor_2d(i == 1   ? GGML_TYPE_F16
                                          : i == 2 ? GGML_TYPE_Q4_0
                                                   : GGML_TYPE_Q8_0,
                                          64, i == 5 ? 7 : 16);
        slots.push_back({i == 3 ? "q_proj" : "up_proj", i == 4 ? 2 : 1, src, &shadow[i]});
    }
    auto* buf = ggml_backend_alloc_ctx_tensors_from_buft(weights.raw_context(), backend.buffer_type());
    ggml_backend_buffer_clear(buf, 0);
    auto ref = slots;
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t packed = nullptr;
    auto r = derive_seq_q8_0_shadow(backend, spec.scope, spec.layers, "test", slots, &ctx, &packed, true);
    if (r.derived != int(p0_i8mm() && backend.cpu_repack_buffer_type())) return 2;
    for (int i = 0; i < 6; ++i)
        if ((shadow[i] != ref[i].src) != (i == 0 && r.derived == 1)) return 3;
    if (packed) ggml_backend_buffer_free(packed);
    if (ctx) ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    return 0;
}
