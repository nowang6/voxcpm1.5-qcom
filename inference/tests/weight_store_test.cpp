/**
 * @file weight_store_test.cpp
 * @brief VoxCPMWeightStore：临时小 GGUF 的 KV/张量读取、缺失张量、类型与形状、多模型共享与释放顺序
 *
 * 夹具在进程内生成 GGUF（F32/F16/Q8_0 混合、各类 KV），BaseLMModel 作为消费方覆盖
 * 缺失张量与必填键缺失路径；临时目录随夹具析构清理，可重复创建。
 */

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "fixtures.h"
#include "lm_fixture.h"
#include "test_utils.h"
#include "voxcpm/backend.h"
#include "voxcpm/base-lm.h"
#include "voxcpm/weight-store.h"

namespace {

std::vector<float> lcg(size_t n, unsigned seed) {
    std::vector<float> out(n);
    uint32_t state = seed * 2654435761u + 3u;
    for (auto& v : out) {
        state = state * 1664525u + 1013904223u;
        v = (int(state >> 8) - 8388608) / 8388608.0f;
    }
    return out;
}

// 混合类型与各 KV 类型的最小 GGUF
std::string write_mixed(vt::TempDir& dir) {
    vt::GgufWriter w;
    w.u32("k.u32", 7);
    w.boolean("k.bool", true);
    w.u32("k.u32_as_bool", 1);
    w.f32("k.f32", 1.5f);
    w.str("k.str", "hello");
    w.f32_array("k.f32arr", {1.0f, 2.5f, -3.0f});
    w.i32_array("k.i32arr", {4, -5, 6});
    w.tensor_f32("t.f32", {3, 2}, {1, 2, 3, 4, 5, 6});
    w.tensor_f16("t.f16", {4}, {0.5f, -1.25f, 100.0f, 0.0f});
    w.tensor("t.q8_0", GGML_TYPE_Q8_0, {64, 2}, lcg(128, 9u));
    w.tensor_f32("t.bias", {3}, {0.1f, 0.2f, 0.3f});
    const std::string path = dir.path("mixed.gguf");
    vt::expect(w.write(path), "写出混合 GGUF");
    return path;
}

void kv_and_tensor_readback() {
    vt::TempDir dir("weight-store-");
    voxcpm::VoxCPMBackend backend(1);
    voxcpm::VoxCPMWeightStore store;
    vt::expect(!store.owns_storage(), "加载前不拥有存储");
    vt::expect_eq(store.tensor_count(), 0, "加载前张量数 0");
    vt::expect(store.get_tensor("t.f32") == nullptr, "加载前取张量为空");
    vt::expect(store.load_from_file(write_mixed(dir), backend), "加载混合 GGUF");
    vt::expect(store.owns_storage(), "加载后拥有存储");
    vt::expect_eq(store.tensor_count(), 4, "张量数");

    uint32_t u = 0;
    vt::expect(store.get_u32("k.u32", u) && u == 7, "u32");
    bool b = false;
    vt::expect(store.get_bool("k.bool", b) && b, "bool");
    vt::expect(store.get_bool("k.u32_as_bool", b) && b, "u32 作为 bool");
    vt::expect(store.get_u32("k.u32_as_bool", u) && u == 1, "u32 原值");
    float f = 0.0f;
    vt::expect(store.get_f32("k.f32", f) && f == 1.5f, "f32");
    std::string s;
    vt::expect(store.get_string("k.str", s) && s == "hello", "string");
    std::vector<float> fa;
    vt::expect(store.get_f32_array("k.f32arr", fa), "f32 数组");
    vt::expect_vector(fa, std::vector<float>{1.0f, 2.5f, -3.0f}, "f32 数组内容");
    std::vector<int> ia;
    vt::expect(store.get_i32_array("k.i32arr", ia), "i32 数组");
    vt::expect_vector(ia, std::vector<int>{4, -5, 6}, "i32 数组内容");
    // 类型不符 / 缺失 → false 且不改动值
    f = 42.0f;
    vt::expect(!store.get_f32("k.str", f) && f == 42.0f, "string 键取 f32 失败且值不变");
    vt::expect(!store.get_f32_array("k.i32arr", fa), "i32 数组取 f32 数组失败");
    vt::expect(!store.get_f32_array("k.f32", fa), "标量取数组失败");
    vt::expect(!store.get_bool("k.f32", b), "f32 键取 bool 失败");
    vt::expect(!store.get_string("missing", s) && s == "hello", "缺失键失败且值不变");
    vt::expect(!store.get_u32("missing", u) && u == 1, "缺失 u32 失败");
    vt::expect(!store.get_tensor(nullptr), "空名取张量为空");

    // 张量类型与形状
    ggml_tensor* t32 = store.get_tensor("t.f32");
    vt::expect(t32 != nullptr && t32->type == GGML_TYPE_F32, "F32 类型");
    vt::expect(t32->ne[0] == 3 && t32->ne[1] == 2 && t32->ne[2] == 1, "F32 形状 [3,2]");
    vt::expect_eq(ggml_nbytes(t32), static_cast<size_t>(6 * sizeof(float)), "F32 字节数");
    std::vector<float> data(6);
    backend.tensor_get(t32, data.data(), 0, data.size() * sizeof(float));
    vt::expect_vector(data, std::vector<float>{1, 2, 3, 4, 5, 6}, "F32 数据逐元素");
    ggml_tensor* t16 = store.get_tensor("t.f16");
    vt::expect(t16 != nullptr && t16->type == GGML_TYPE_F16, "F16 按文件类型常驻");
    vt::expect_eq(t16->ne[0], static_cast<int64_t>(4), "F16 形状");
    std::vector<float> h(4);
    voxcpm::f16_to_f32_buf(h.data(), t16->data, 4);
    vt::expect_vector(h, std::vector<float>{0.5f, -1.25f, 100.0f, 0.0f}, "F16 数据（F16 精确值）");
    ggml_tensor* tq = store.get_tensor("t.q8_0");
    vt::expect(tq != nullptr && tq->type == GGML_TYPE_Q8_0, "Q8_0 按文件类型常驻");
    vt::expect_eq(ggml_nbytes(tq), vt::tensor_bytes(GGML_TYPE_Q8_0, {64, 2}), "Q8_0 字节数");
    vt::expect(store.buffer_size() >= ggml_nbytes(t32) + ggml_nbytes(t16) + ggml_nbytes(tq) + 12, "权重缓冲区容量");
    vt::expect(store.buffer() != nullptr && store.gguf() != nullptr && store.ggml_ctx() != nullptr, "存储句柄");
    vt::expect(!store.path().empty(), "路径记录");

    // 重复加载：同路径幂等，不同路径拒绝（避免双重驻留）
    vt::expect(store.load_from_file(store.path(), backend), "同路径重复加载幂等");
    vt::expect(!store.load_from_file(dir.path("other.gguf"), backend), "已拥有存储时不同路径拒绝");
    voxcpm::VoxCPMWeightStore missing;
    vt::expect(!missing.load_from_file(dir.path("nonexistent.gguf"), backend), "文件不存在失败");
    vt::expect(!missing.owns_storage(), "失败后不拥有存储");
}

void missing_tensor_rejected_by_model() {
    vt::TempDir dir("weight-store-");
    voxcpm::VoxCPMBackend backend(1);
    // 缺 fsq_layer.in_proj.weight
    {
        vt::SmallLmGguf fx;
        fx.drop_tensor("fsq_layer.in_proj.weight");
        auto store = std::make_shared<voxcpm::VoxCPMWeightStore>();
        vt::expect(store->load_from_file(fx.write(dir, "no-fsq.gguf"), backend), "加载");
        voxcpm::BaseLMModel model;
        vt::expect(!model.load_from_store(store), "缺失 fsq 权重须失败");
    }
    // 缺末层 norm（output_norm 必填）
    {
        vt::SmallLmGguf fx;
        fx.drop_tensor("base_lm.norm.weight");
        auto store = std::make_shared<voxcpm::VoxCPMWeightStore>();
        store->load_from_file(fx.write(dir, "no-norm.gguf"), backend);
        voxcpm::BaseLMModel model;
        vt::expect(!model.load_from_store(store), "缺失 output_norm 须失败");
    }
    // 必填键缺失（max_length）→ hparams 加载失败
    {
        vt::SmallLmGguf fx;
        fx.drop_key("voxcpm_lm_config_max_length");
        auto store = std::make_shared<voxcpm::VoxCPMWeightStore>();
        store->load_from_file(fx.write(dir, "no-maxlen.gguf"), backend);
        voxcpm::BaseLMModel model;
        vt::expect(!model.load_from_store(store), "缺失 max_length 键须失败");
    }
    // 空_store → 失败
    {
        voxcpm::BaseLMModel model;
        vt::expect(!model.load_from_store(nullptr), "空 store 须失败");
    }
    // 完整夹具通过
    {
        vt::SmallLmGguf fx;
        auto store = std::make_shared<voxcpm::VoxCPMWeightStore>();
        vt::expect(store->load_from_file(fx.write(dir, "ok.gguf"), backend), "加载");
        voxcpm::BaseLMModel model;
        vt::expect(model.load_from_store(store), "完整夹具加载成功");
        vt::expect_eq(model.config().hidden_size, fx.config().hidden, "配置从 GGUF 读取");
        vt::expect_eq(model.config().n_kv_heads, fx.config().n_kv_head, "GQA KV 头数从 GGUF 读取");
    }
}

void shared_store_and_release_order() {
    vt::TempDir dir("weight-store-");
    voxcpm::VoxCPMBackend backend(1);
    vt::SmallLmGguf fx;
    const std::string path = fx.write(dir, "shared.gguf");
    std::shared_ptr<voxcpm::VoxCPMWeightStore> store = std::make_shared<voxcpm::VoxCPMWeightStore>();
    vt::expect(store->load_from_file(path, backend), "加载");
    voxcpm::BaseLMModel a, b;
    vt::expect(a.load_from_store(store) && b.load_from_store(store), "两个模型共享 store");
    // 权重指针同一：模型不拷贝张量
    vt::expect(a.head_weights().fsq_in_w == b.head_weights().fsq_in_w &&
                   a.head_weights().fsq_in_w == store->get_tensor("fsq_layer.in_proj.weight"),
               "两模型引用同一权重张量");
    vt::expect(a.ensure_derived_weights(backend) && b.ensure_derived_weights(backend), "各自派生 KV");
    vt::expect(a.kv_k(0) != b.kv_k(0), "各自 KV cache 独立");
    // 释放顺序：调用方释放 store 引用后，模型仍持有存储（shared_ptr），权重可继续计算
    const size_t refs = store.use_count();
    vt::expect(refs >= 3, "store 被两个模型与调用方共享");
    store.reset();
    voxcpm::VoxCPMContext ctx(voxcpm::ContextType::Graph, 64, 64);
    ggml_tensor* in = ctx.new_tensor_2d(GGML_TYPE_F32, a.config().hidden_size, 1);
    ggml_set_input(in);
    ggml_tensor* out = a.forward_fsq(ctx, in);
    ggml_set_output(out);
    ggml_cgraph* g = ctx.new_graph();
    ctx.build_forward(g, out);
    backend.reserve_compute_memory(g, "ws-test");
    backend.alloc_graph(g, "ws-test");
    const std::vector<float> x = lcg(static_cast<size_t>(a.config().hidden_size), 5u);
    backend.tensor_set(in, x.data(), 0, x.size() * sizeof(float));
    vt::expect(backend.compute(g) == GGML_STATUS_SUCCESS, "store 释放后模型仍可计算");
    std::vector<float> y(x.size());
    backend.tensor_get(out, y.data(), 0, y.size() * sizeof(float));
    for (float v : y) vt::expect(std::isfinite(v), "输出有限");
    // 模型先于 backend 析构：按作用域逆序（模型 → ctx → backend）
}

}  // namespace

int main() {
    return vt::run("weight-store", {{"KV 与张量读取、类型与形状", kv_and_tensor_readback},
                                    {"缺失张量与必填键拒绝", missing_tensor_rejected_by_model},
                                    {"多模型共享与释放顺序", shared_store_and_release_order}});
}
