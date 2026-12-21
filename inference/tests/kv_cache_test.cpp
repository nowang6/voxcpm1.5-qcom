/**
 * @file kv_cache_test.cpp
 * @brief KV Cache 与静态图复用：llama-graph 生产建图在 prefill / 单步 / 双模型共享 arena 下的行为
 *
 * 夹具为满足 flash_attn_ext 约束的小尺寸 GQA（4 查询头 / 2 KV 头、head_dim 32、1 层、
 * KV 容量 32），权重来自临时 GGUF，经 BaseLMModel::load_from_store → ensure_derived_weights
 * 走生产派生路径。两个 BaseLMModel 实例共享权重 store 与 backend arena，模拟 BaseLM 与
 * ResidualLM 交替执行。
 *
 * 浮点容差（预先声明）：完整序列 attention 读图内 F32 K/V，单步读 F16 cache（11 位尾数，
 * 相对误差 ~5e-4），经 softmax 加权平均与末层 rms_norm 后输出差 O(1e-3)；取 2e-2（20 倍
 * 余量），结构性错误（错槽位、漏 mask）会造成 O(1) 偏差。KV cache 本身两条路径同为 F32→F16
 * 舍入的相同值，须逐位一致。
 */

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "fixtures.h"
#include "lm_fixture.h"
#include "test_utils.h"
#include "tts/ar_control.h"
#include "tts/tts_utils.h"
#include "voxcpm/backend.h"
#include "voxcpm/base-lm.h"
#include "voxcpm/prefill.h"
#include "voxcpm/weight-store.h"

namespace {

using voxcpm::BaseLMModel;
using voxcpm::VoxCPMContext;

constexpr int kH = 128, kD = 32, kNKV = 2, kL = 32;
constexpr int kT = 8;  // prefill 长度
constexpr int kS = 6;  // 单步数
constexpr int kKV = kT + kS;
constexpr float kStepTol = 2e-2f;

std::vector<float> lcg(size_t n, float scale, unsigned seed) {
    std::vector<float> out(n);
    uint32_t state = seed * 2654435761u + 7u;
    for (auto& v : out) {
        state = state * 1664525u + 1013904223u;
        v = scale * (int(state >> 8) - 8388608) / 8388608.0f;
    }
    return out;
}

// 整个 KV cache 的主机快照：每层 K/V 的 F16 原始位
struct Cache {
    std::vector<std::vector<ggml_fp16_t>> k, v;
};

struct Model {
    voxcpm::VoxCPMBackend& backend;
    std::unique_ptr<BaseLMModel> lm = std::make_unique<BaseLMModel>();
    std::unique_ptr<VoxCPMContext> step_ctx;
    ggml_tensor* step_in = nullptr;
    ggml_tensor* raw = nullptr;
    ggml_tensor* fsq = nullptr;
    ggml_tensor* stop = nullptr;
    ggml_cgraph* step_graph = nullptr;
    int n_kv_max = 0;
    std::vector<ggml_fp16_t> mask;

    explicit Model(voxcpm::VoxCPMBackend& b)
        : backend(b) {}

    void build_step(int kv_max) {
        n_kv_max = kv_max;
        step_ctx = std::make_unique<VoxCPMContext>(voxcpm::ContextType::Graph, 2048, 8192);
        step_in = step_ctx->new_tensor_2d(GGML_TYPE_F32, kH, 1);
        ggml_set_input(step_in);
        const voxcpm::BaseLMOutputs out = lm->forward_step(*step_ctx, step_in, kv_max);
        raw = out.raw_hidden;
        fsq = out.fsq_hidden;
        stop = out.stop_logits;
        ggml_set_output(raw);
        ggml_set_output(fsq);
        ggml_set_output(stop);
        step_graph = step_ctx->new_graph();
        step_ctx->build_forward(step_graph, fsq);
        step_ctx->build_forward(step_graph, stop);
        for (ggml_tensor* s : out.sinks) step_ctx->build_forward(step_graph, s);
        mask.assign(static_cast<size_t>(kv_max), 0);
    }
    void reserve() {
        backend.reserve_compute_memory(step_graph, "kv-test.step");
    }
    void alloc() {
        backend.alloc_graph(step_graph, "kv-test.step");
    }
    // 与 run_ar_loop 同序：位置、mask、输入紧接本图 compute
    std::vector<float> run_step(const std::vector<float>& x, int pos) {
        const int32_t pos_i32 = pos;
        for (int i = 0; i < n_kv_max; ++i)
            mask[static_cast<size_t>(i)] = ggml_fp32_to_fp16(i <= pos ? 0.0f : -INFINITY);
        backend.tensor_set(lm->pos_tensor(), &pos_i32, 0, sizeof(pos_i32));
        backend.tensor_set(lm->attn_mask_tensor(), mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
        backend.tensor_set(step_in, x.data(), 0, x.size() * sizeof(float));
        vt::expect(backend.compute(step_graph) == GGML_STATUS_SUCCESS, "step compute");
        std::vector<float> y(static_cast<size_t>(kH));
        backend.tensor_get(raw, y.data(), 0, y.size() * sizeof(float));
        for (float v : y) vt::expect(std::isfinite(v), "step 输出有限");
        std::vector<float> stop_host(2);
        backend.tensor_get(stop, stop_host.data(), 0, 2 * sizeof(float));
        vt::expect(std::isfinite(stop_host[0]) && std::isfinite(stop_host[1]), "stop logits 有限");
        return y;
    }
    Cache snapshot() const {
        Cache c;
        for (int i = 0; i < lm->config().n_layer; ++i) {
            c.k.emplace_back(ggml_nelements(lm->kv_k(i)));
            c.v.emplace_back(ggml_nelements(lm->kv_v(i)));
            backend.tensor_get(lm->kv_k(i), c.k.back().data(), 0, c.k.back().size() * sizeof(ggml_fp16_t));
            backend.tensor_get(lm->kv_v(i), c.v.back().data(), 0, c.v.back().size() * sizeof(ggml_fp16_t));
        }
        return c;
    }
    void clear() {
        kv_clear(*lm);
    }
    // 用哨兵填充 [first, last) 槽位的全部 K/V（host 侧写回）
    void fill_slots(int first, int last, ggml_fp16_t sentinel) {
        Cache c = snapshot();
        const size_t plane = static_cast<size_t>(kD) * kL;  // 每个 KV 头的 [D, L] 平面
        for (auto* kv : {&c.k, &c.v})
            for (auto& layer : *kv)
                for (int s = first; s < last; ++s)
                    for (int h = 0; h < kNKV; ++h)
                        for (int d = 0; d < kD; ++d) layer[h * plane + static_cast<size_t>(s) * kD + d] = sentinel;
        write_back(c);
    }
    void write_back(const Cache& c) {
        for (int i = 0; i < lm->config().n_layer; ++i) {
            backend.tensor_set(lm->kv_k(i), c.k[static_cast<size_t>(i)].data(), 0,
                               c.k[static_cast<size_t>(i)].size() * sizeof(ggml_fp16_t));
            backend.tensor_set(lm->kv_v(i), c.v[static_cast<size_t>(i)].data(), 0,
                               c.v[static_cast<size_t>(i)].size() * sizeof(ggml_fp16_t));
        }
    }
};

// 槽位 s 的全部 (d, h) 元素是否满足谓词
template <typename Pred>
bool slot_all(const Cache& c, int layer, int slot, Pred pred) {
    const size_t plane = static_cast<size_t>(kD) * kL;
    for (int h = 0; h < kNKV; ++h)
        for (int d = 0; d < kD; ++d) {
            const size_t idx = h * plane + static_cast<size_t>(slot) * kD + d;
            if (!pred(c.k[static_cast<size_t>(layer)][idx]) || !pred(c.v[static_cast<size_t>(layer)][idx]))
                return false;
        }
    return true;
}

bool cache_equal(const Cache& a, const Cache& b, const std::string& what) {
    bool ok = true;
    for (size_t l = 0; l < a.k.size(); ++l) {
        vt::expect_bit_exact(a.k[l].data(), b.k[l].data(), a.k[l].size() * sizeof(ggml_fp16_t),
                             what + " K 层 " + std::to_string(l));
        vt::expect_bit_exact(a.v[l].data(), b.v[l].data(), a.v[l].size() * sizeof(ggml_fp16_t),
                             what + " V 层 " + std::to_string(l));
    }
    return ok;
}

// 全序列 prefill 图（一次构建，可重复执行）
struct PrefillGraph {
    voxcpm::VoxCPMBackend& backend;
    BaseLMModel& lm;
    int T;
    std::unique_ptr<VoxCPMContext> ctx = std::make_unique<VoxCPMContext>(voxcpm::ContextType::Graph, 4096, 8192);
    ggml_tensor* in = nullptr;
    ggml_tensor* out = nullptr;
    ggml_cgraph* graph = nullptr;

    PrefillGraph(voxcpm::VoxCPMBackend& b, BaseLMModel& m, int t)
        : backend(b), lm(m), T(t) {
        in = ctx->new_tensor_2d(GGML_TYPE_F32, kH, t);
        ggml_set_input(in);
        ggml_tensor* pos = ggml_view_1d(ctx->raw_context(), lm.pos_seq_tensor(), t, 0);
        ggml_tensor* mask = voxcpm::PrefillModel::build_causal_mask(ctx->raw_context(), pos, t);
        std::vector<ggml_tensor*> sinks;
        out = lm.forward_seq(*ctx, in, mask, t, /*n_past=*/0, sinks);
        ggml_set_output(out);
        graph = ctx->new_graph();
        ctx->build_forward(graph, out);
        for (ggml_tensor* s : sinks) ctx->build_forward(graph, s);
    }
    void reserve() {
        backend.reserve_compute_memory(graph, "kv-test.prefill");
    }
    void alloc() {
        backend.alloc_graph(graph, "kv-test.prefill");
    }
    // 返回 [H, T] 列主序输出
    std::vector<float> run(const std::vector<float>& x) {
        vt::expect_eq(x.size(), static_cast<size_t>(kH) * T, "prefill 输入大小");
        backend.tensor_set(in, x.data(), 0, x.size() * sizeof(float));
        vt::expect(backend.compute(graph) == GGML_STATUS_SUCCESS, "prefill compute");
        std::vector<float> y(static_cast<size_t>(kH) * T);
        backend.tensor_get(out, y.data(), 0, y.size() * sizeof(float));
        for (float v : y) vt::expect(std::isfinite(v), "prefill 输出有限");
        return y;
    }
};

struct Harness {
    vt::TempDir dir{"kv-cache-"};
    voxcpm::VoxCPMBackend backend{2};
    std::shared_ptr<voxcpm::VoxCPMWeightStore> store = std::make_shared<voxcpm::VoxCPMWeightStore>();
    Model base{backend}, peer{backend};
    std::unique_ptr<PrefillGraph> full, pre;
    std::vector<float> x_full = lcg(static_cast<size_t>(kH) * kKV, 0.5f, 3u);
    std::vector<float> x_token(int t) const {
        return std::vector<float>(x_full.begin() + t * kH, x_full.begin() + (t + 1) * kH);
    }

    Harness() {
        vt::SmallLmGguf fx;
        vt::expect(store->load_from_file(fx.write(dir), backend), "加载夹具 GGUF");
        vt::expect(base.lm->load_from_store(store) && peer.lm->load_from_store(store), "双模型共享 store 加载");
        base.lm->set_kv_capacity(kL);
        peer.lm->set_kv_capacity(kL);
        vt::expect(base.lm->ensure_derived_weights(backend) && peer.lm->ensure_derived_weights(backend), "派生张量");
        // 最大的图先 reserve，再 alloc 全部：避免后续 reserve 扩容使已 alloc 图的张量悬垂
        full = std::make_unique<PrefillGraph>(backend, *base.lm, kKV);
        pre = std::make_unique<PrefillGraph>(backend, *base.lm, kT);
        base.build_step(kKV);
        peer.build_step(kKV);
        full->reserve();
        pre->reserve();
        base.reserve();
        peer.reserve();
        full->alloc();
        pre->alloc();
        base.alloc();
        peer.alloc();
    }
};

std::unique_ptr<Harness> h;

void init_zero_and_derived_persistent() {
    for (Model* m : {&h->base, &h->peer}) {
        // 派生 buffer 由 backend 分配，不保证清零；引擎在 prefill 前显式 kv_clear（run_prefill），
        // 此处验证清零后 K、V 全零位
        m->clear();
        const Cache c = m->snapshot();
        for (size_t l = 0; l < c.k.size(); ++l) {
            for (auto bits : c.k[l]) vt::expect_eq(static_cast<uint16_t>(bits), uint16_t{0}, "kv_clear 后 K 全零");
            for (auto bits : c.v[l]) vt::expect_eq(static_cast<uint16_t>(bits), uint16_t{0}, "kv_clear 后 V 全零");
        }
        vt::expect_eq(m->lm->config().max_length, kL, "容量");
        vt::expect_eq(ggml_nelements(m->lm->kv_k(0)), static_cast<int64_t>(kD) * kL * kNKV,
                      "KV cache 形状 [D, L, nKV]");
        // 派生后容量收缩为 no-op；派生幂等
        m->lm->set_kv_capacity(kL / 2);
        vt::expect_eq(m->lm->config().max_length, kL, "派生后 set_kv_capacity 不生效");
        vt::expect(m->lm->ensure_derived_weights(h->backend), "ensure_derived_weights 幂等");
    }
    vt::expect(h->base.lm->head_weights().fsq_in_w == h->peer.lm->head_weights().fsq_in_w &&
                   h->base.lm->head_weights().fsq_in_w == h->store->get_tensor("fsq_layer.in_proj.weight"),
               "双模型共享同一权重张量");
    vt::expect(h->base.lm->kv_k(0) != h->peer.lm->kv_k(0) && h->base.lm->kv_k(0)->data != h->peer.lm->kv_k(0)->data,
               "双模型 KV cache 各自独立");
}

void prefill_writes_only_prefix() {
    h->base.clear();
    std::vector<float> x(h->x_full.begin(), h->x_full.begin() + kH * kT);
    const std::vector<float> y = h->pre->run(x);
    vt::expect_eq(y.size(), static_cast<size_t>(kH) * kT, "prefill 输出 [H, T]");
    const Cache c = h->base.snapshot();
    for (int l = 0; l < h->base.lm->config().n_layer; ++l) {
        for (int s = 0; s < kL; ++s) {
            const bool zero = slot_all(c, l, s, [](ggml_fp16_t v) { return v == 0; });
            if (s < kT)
                vt::expect(!zero, "槽位 [0,T) 须被写入 @" + std::to_string(s));
            else
                vt::expect(zero, "槽位 [T,L) 须保持零 @" + std::to_string(s));
        }
    }
}

void prefill_memory_release_keeps_cache() {
    const Cache before = h->base.snapshot();
    const size_t arena = h->backend.compute_buffer_size();
    // 释放 prefill 计算内存（图 ctx 析构），复用 arena；KV 在持久 buffer 不受影响
    h->pre.reset();
    vt::expect_eq(h->backend.compute_buffer_size(), arena, "arena 大小不变");
    cache_equal(h->base.snapshot(), before, "释放 prefill 图后 KV 持久");
    // 重建 prefill 图（arena 已足够大，不扩容）并重新 alloc 后仍可执行
    h->pre = std::make_unique<PrefillGraph>(h->backend, *h->base.lm, kT);
    h->pre->reserve();
    h->pre->alloc();
    h->base.alloc();
    h->peer.alloc();
    std::vector<float> x(h->x_full.begin(), h->x_full.begin() + kH * kT);
    h->base.clear();
    const std::vector<float> y = h->pre->run(x);
    vt::expect_eq(y.size(), static_cast<size_t>(kH) * kT, "重建后 prefill 可执行");
    cache_equal(h->base.snapshot(), before, "重建 prefill 图后结果逐位一致");
}

void full_sequence_vs_prefill_plus_steps() {
    // 参考：完整因果序列一次前向
    h->base.clear();
    const std::vector<float> ref = h->full->run(h->x_full);
    const Cache cache_ref = h->base.snapshot();
    // 对照：prefill T 后逐步 T..T+S−1
    h->base.clear();
    h->pre->run(std::vector<float>(h->x_full.begin(), h->x_full.begin() + kH * kT));
    float max_err = 0.0f;
    int max_pos = -1, max_dim = -1;
    for (int i = 0; i < kS; ++i) {
        const std::vector<float> got = h->base.run_step(h->x_token(kT + i), kT + i);
        for (int d = 0; d < kH; ++d) {
            const float want = ref[static_cast<size_t>(kT + i) * kH + d];
            const float err = std::fabs(got[static_cast<size_t>(d)] - want);
            if (err > max_err) {
                max_err = err;
                max_pos = kT + i;
                max_dim = d;
            }
        }
        vt::expect(max_err <= kStepTol, "单步 vs 完整序列 max|Δ|=" + std::to_string(max_err) +
                                            " @pos=" + std::to_string(max_pos) + ",dim=" + std::to_string(max_dim));
    }
    std::fprintf(stderr, "  [kv-cache] prefill+step vs full: max|Δ|=%.3e @pos=%d,dim=%d (tol %.0e)\n", max_err, max_pos,
                 max_dim, kStepTol);
    // 两条路径写入的 K/V 同为相同 F32 值的 F16 舍入，须逐位一致
    cache_equal(h->base.snapshot(), cache_ref, "prefill+step vs full 的 KV cache");
    // 完整序列重复执行（静态图复用）结果逐位一致
    h->base.clear();
    const std::vector<float> again = h->full->run(h->x_full);
    vt::expect_vector(again, ref, "静态 prefill 图重复执行");
}

void interleaved_models_keep_own_caches() {
    // 交替执行 BaseLM 与"ResidualLM"（共享 arena 的另一实例），各自缓存互不覆盖
    h->base.clear();
    h->peer.clear();
    h->pre->run(std::vector<float>(h->x_full.begin(), h->x_full.begin() + kH * kT));
    const Cache base_after_prefill = h->base.snapshot();
    const std::vector<float> a0 = h->base.run_step(h->x_token(kT), kT);
    const Cache base_a0 = h->base.snapshot();
    const std::vector<float> b0 = h->peer.run_step(h->x_token(kT), kT);
    cache_equal(h->base.snapshot(), base_a0, "peer 单步后 base KV 不变");
    const Cache peer_b0 = h->peer.snapshot();
    const std::vector<float> a1 = h->base.run_step(h->x_token(kT + 1), kT + 1);
    cache_equal(h->peer.snapshot(), peer_b0, "base 单步后 peer KV 不变");
    const Cache base_a1 = h->base.snapshot();
    const std::vector<float> b1 = h->peer.run_step(h->x_token(kT + 1), kT + 1);
    cache_equal(h->base.snapshot(), base_a1, "peer 第二步后 base KV 不变");
    vt::expect(!slot_all(peer_b0, 0, kT, [](ggml_fp16_t v) { return v == 0; }), "peer 自己的槽位 T 非零");
    vt::expect(slot_all(base_a0, 0, kT + 1, [](ggml_fp16_t v) { return v == 0; }), "base 槽位 T+1 在第二步前仍为零");
    vt::expect(!slot_all(base_a1, 0, kT + 1, [](ggml_fp16_t v) { return v == 0; }), "base 槽位 T+1 在第二步后非零");
    (void)a1;
    (void)b1;
    // 交替执行不改变各模型自己的输出：再跑一遍 base 第 T 步（重置后）与 a0 逐位一致
    h->base.clear();
    h->pre->run(std::vector<float>(h->x_full.begin(), h->x_full.begin() + kH * kT));
    h->peer.run_step(h->x_token(kT), kT);
    const std::vector<float> a0_again = h->base.run_step(h->x_token(kT), kT);
    vt::expect_vector(a0_again, a0, "peer 计算穿插后 base 输出逐位不变");
    vt::expect(b0.size() == kH, "peer 输出尺寸");
}

void step_writes_only_its_slot() {
    h->base.clear();
    h->pre->run(std::vector<float>(h->x_full.begin(), h->x_full.begin() + kH * kT));
    for (int pos = kT; pos < kKV; ++pos) {
        const Cache before = h->base.snapshot();
        h->base.run_step(h->x_token(pos), pos);
        const Cache after = h->base.snapshot();
        for (int l = 0; l < h->base.lm->config().n_layer; ++l)
            for (int s = 0; s < kL; ++s) {
                const size_t plane = static_cast<size_t>(kD) * kL;
                bool same = true;
                for (int hidx = 0; hidx < kNKV && same; ++hidx)
                    for (int d = 0; d < kD; ++d) {
                        const size_t idx = hidx * plane + static_cast<size_t>(s) * kD + d;
                        same = before.k[static_cast<size_t>(l)][idx] == after.k[static_cast<size_t>(l)][idx] &&
                               before.v[static_cast<size_t>(l)][idx] == after.v[static_cast<size_t>(l)][idx];
                    }
                if (s == pos) {
                    vt::expect(!same, "本步槽位须被写入 @" + std::to_string(pos));
                    vt::expect(!slot_all(after, l, s, [](ggml_fp16_t v) { return v == 0; }), "本步槽位非零");
                } else {
                    vt::expect(same, "其他槽位不变 @" + std::to_string(s) + "（pos=" + std::to_string(pos) + "）");
                }
            }
    }
}

void prefix_mask_ignores_future_sentinels() {
    // 未来槽位填有限非零哨兵，与零填充结果逐位比较
    h->base.clear();
    h->pre->run(std::vector<float>(h->x_full.begin(), h->x_full.begin() + kH * kT));
    const std::vector<float> out_zero = h->base.run_step(h->x_token(kT), kT);
    const Cache snap_zero = h->base.snapshot();
    h->base.clear();
    h->pre->run(std::vector<float>(h->x_full.begin(), h->x_full.begin() + kH * kT));
    h->base.fill_slots(kT + 1, kL, ggml_fp32_to_fp16(0.5f));
    const std::vector<float> out_sent = h->base.run_step(h->x_token(kT), kT);
    vt::expect_vector(out_sent, out_zero, "前缀 mask 屏蔽未来哨兵");
    const Cache snap_sent = h->base.snapshot();
    vt::expect(slot_all(snap_sent, 0, kT + 1, [](ggml_fp16_t v) { return v == ggml_fp32_to_fp16(0.5f); }),
               "哨兵槽位未被本步改写");
    // 反向对照：mask 放开未来槽位时哨兵进入注意力，输出必须改变（证明哨兵可见、测试有效）
    h->base.clear();
    h->pre->run(std::vector<float>(h->x_full.begin(), h->x_full.begin() + kH * kT));
    h->base.fill_slots(kT + 1, kL, ggml_fp32_to_fp16(0.5f));
    std::vector<float> open(kKV, 0.0f);
    std::vector<ggml_fp16_t> open_mask(kKV);
    for (int i = 0; i < kKV; ++i) open_mask[static_cast<size_t>(i)] = ggml_fp32_to_fp16(0.0f);
    const int32_t pos = kT;
    h->backend.tensor_set(h->base.lm->pos_tensor(), &pos, 0, sizeof(pos));
    h->backend.tensor_set(h->base.lm->attn_mask_tensor(), open_mask.data(), 0, open_mask.size() * sizeof(ggml_fp16_t));
    h->backend.tensor_set(h->base.step_in, h->x_token(kT).data(), 0, kH * sizeof(float));
    vt::expect(h->backend.compute(h->base.step_graph) == GGML_STATUS_SUCCESS, "compute");
    std::vector<float> out_open(static_cast<size_t>(kH));
    h->backend.tensor_get(h->base.raw, out_open.data(), 0, out_open.size() * sizeof(float));
    vt::expect(out_open != out_zero, "放开 mask 后哨兵改变输出（反向对照）");
    (void)open;
}

void out_of_range_inputs_rejected() {
    // mask 写入超出容量：tensor_set 在调用 ggml 前抛错
    std::vector<ggml_fp16_t> too_long(static_cast<size_t>(kL) + 1, 0);
    bool caught = false;
    try {
        h->backend.tensor_set(h->base.lm->attn_mask_tensor(), too_long.data(), 0,
                              too_long.size() * sizeof(ggml_fp16_t));
    } catch (const voxcpm::Error&) {
        caught = true;
    }
    vt::expect(caught, "超容量 mask 写入须被拒绝");
    bool null_caught = false;
    try {
        h->backend.tensor_set(h->base.step_in, nullptr, 0, 4);
    } catch (const voxcpm::Error&) {
        null_caught = true;
    }
    vt::expect(null_caught, "空指针输入须被拒绝");
    vt::expect(!voxcpm::ar_control::check_step_position(kKV, kKV, kL).empty(), "pos == n_kv_max 越界");
    vt::expect(voxcpm::ar_control::check_step_position(kKV - 1, kKV, kL).empty(), "最后合法位置通过");
}

}  // namespace

int main() {
    h = std::make_unique<Harness>();
    const int rc = vt::run("kv-cache", {{"初始化全零与派生张量持久", init_zero_and_derived_persistent},
                                        {"prefill 只写 [0,T)", prefill_writes_only_prefix},
                                        {"释放 prefill 计算内存后 KV 持久", prefill_memory_release_keeps_cache},
                                        {"完整序列 vs prefill+逐步", full_sequence_vs_prefill_plus_steps},
                                        {"双模型交替执行各自 KV 独立", interleaved_models_keep_own_caches},
                                        {"单步只写本步槽位", step_writes_only_its_slot},
                                        {"前缀 mask 屏蔽未来哨兵", prefix_mask_ignores_future_sentinels},
                                        {"越界输入在 ggml 前拒绝", out_of_range_inputs_rejected}});
    h.reset();
    return rc;
}
