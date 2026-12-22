"""与 ggml 参考实现字节一致的 Q8_0 / Q4_0 / F16 伪量化（torch 实现，支持 STE）。

建模对象是离线写盘路径：quantization/quantize.cpp 的 ggml_quantize_chunk 在无 imatrix 时
直接调用 quantize_row_q{4,8}_0_ref（两份 vendored ggml 该函数逐行相同）。端侧运行时影子
重量化 inference/src/dit-requantize.cpp 有两处差异：:84 用 nearbyintf（半偶）而参考用 roundf
（半整数远离零）；:147 零块尺度写 +0.0 而参考为 max/-8 = −0.0（F16 位 0x8000）。本模块只建模
离线参考，差异由 tests/test_fakequant.py 固定。

规则（dit-qat-distill/README.md §4）：
- 先模拟导出 F16 舍入再转 FP32，沿最后一维（内积维）每 32 个元素连续分块，不跨行。
- 编码用 FP32 尺度，反量化用实际落盘的 F16 尺度；零尺度的倒数按 0 处理。
- Q8_0：d = max|w| / 127，q = roundf(w·(1/d))。
- Q4_0：m = 绝对值最大且最先出现的带符号值，d = m / (−8)，q = min(15, trunc(w·(1/d) + 8.5))；
  元素 j 存低半字节、j+16 存高半字节。
- 拒绝非有限值和不满足分块条件的形状。

激活伪量化（docs/qat-w8a8-plan.md §3.2）：量化权重（Q8_0/Q4_0）矩阵乘的入口按 q8_0_act_round 做动态
Q8_0 分块，F16 权重入口只做 F16 舍入；前向返回舍入值，反向对输入恒等（STE）。教师不加。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

QK = 32
TARGETS = ("f16", "q8_0", "q4_0")
ACT_MODES = ("none", "ggml")  # none = 不模拟激活处理；ggml = 按目标类型模拟 CPU 后端对输入的处理
BLOCK_BYTES = {"q8_0": 34, "q4_0": 18}  # 2 B F16 尺度 + 32 B int8 / 16 B 半字节


def round_half_away(x: torch.Tensor) -> torch.Tensor:
    """C roundf：半整数远离零。torch.round 是半偶，不能用。

    a=|x|; f=floor(a); 结果 = sign(x)·(f + floor(2·(a−f)))。a−f 对有限 fp32 精确（f 由 a 截断得到，
    小数部分位数不超过 a 的有效位），2·(a−f) 亦精确，故对全部有限 fp32 与 roundf 逐位一致。
    """
    a = x.abs()
    f = a.floor()
    return (f + (2.0 * (a - f)).floor()) * torch.sign(x)


def fp16_round(x: torch.Tensor) -> torch.Tensor:
    """模拟导出 F16 舍入（RNE，与 ggml 软件 FP16 及硬件 __fp16 对有限正规数一致）。"""
    return x.to(torch.float16).to(torch.float32)


def q8_0_act_round(x: torch.Tensor) -> torch.Tensor:
    """模拟 ggml CPU 对量化权重矩阵乘的动态激活量化：沿最后一维每 32 个元素一块，
    d = max|x|/127（落盘 F16），q = round_even(x·127/max)，返回 q·fp16(d)，全零块输出零。

    对齐 inference 的 x86 `quantize_row_q8_0`（直接读 F32 激活，`_mm256_round_ps` 半偶舍入）；
    ARM 为 id = 1/d，与 127/max 至多差 1 ulp。既用于执行路径归因（docs/training-P-lr1e-6-degradation.md
    §5.4），也是训练用激活伪量化 fake_quant_act 的基础。
    """
    if x.ndim < 1 or x.shape[-1] % QK:
        raise ValueError(f"激活最后一维须为 {QK} 的倍数，实得 {x.shape[-1] if x.ndim else 0}")
    shape = x.shape
    xb = x.reshape(-1, QK)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    d = fp16_round(amax / 127.0)
    inv = torch.where(amax != 0, 127.0 / amax, torch.zeros_like(amax))
    return (torch.round(xb * inv) * d).reshape(shape)


@dataclass(frozen=True)
class Q8Blocks:
    d_bits: torch.Tensor  # int16 [R, nb]，落盘 F16 尺度的位模式
    q: torch.Tensor  # int8  [R, nb*32]


@dataclass(frozen=True)
class Q4Blocks:
    d_bits: torch.Tensor  # int16 [R, nb]
    nibbles: torch.Tensor  # uint8 [R, nb*16]，字节 j：低半字节=元素 j，高半字节=元素 j+16


def _check(w: torch.Tensor, target: str) -> tuple[int, int]:
    if target not in TARGETS:
        raise ValueError(f"未知目标类型 {target!r}，可选 {TARGETS}")
    if not isinstance(w, torch.Tensor) or w.dtype != torch.float32:
        raise TypeError(f"权重须为 float32 张量，实得 {type(w)} {getattr(w, 'dtype', None)}")
    if w.ndim != 2:
        raise ValueError(f"权重须为二维 [out, in]，实得 ndim={w.ndim}")
    rows, inner = w.shape
    if target != "f16" and inner % QK:
        raise ValueError(f"{target} 要求内积维为 {QK} 的倍数，实得 in={inner}")
    if not torch.isfinite(w).all():
        raise ValueError("权重含非有限值")
    return rows, inner


def _blocks(w: torch.Tensor) -> tuple[torch.Tensor, int]:
    rows, inner = w.shape
    nb = inner // QK
    return fp16_round(w).reshape(rows, nb, QK), nb


def _inv(d: torch.Tensor) -> torch.Tensor:
    """参考实现 `id = d ? 1.0f/d : 0.0f`。"""
    return torch.where(d == 0, torch.zeros_like(d), 1.0 / d)


def _finite_or_zero(x: torch.Tensor) -> torch.Tensor:
    """倒数溢出（amax < ~1e-38）时参考实现的 (int8_t) 转换是 UB；按 gguf.numpy 的实际行为取 0。"""
    return torch.where(torch.isfinite(x), x, torch.zeros_like(x))


def quantize_q8_0(w: torch.Tensor) -> Q8Blocks:
    rows, _ = _check(w, "q8_0")
    blk, nb = _blocks(w)
    d = blk.abs().amax(dim=-1, keepdim=True) / 127.0
    q = _finite_or_zero(round_half_away(blk * _inv(d))).to(torch.int8)
    return Q8Blocks(d.to(torch.float16).view(torch.int16).reshape(rows, nb), q.reshape(rows, nb * QK))


def quantize_q4_0(w: torch.Tensor) -> Q4Blocks:
    rows, _ = _check(w, "q4_0")
    blk, nb = _blocks(w)
    absb = blk.abs()
    amax = absb.amax(dim=-1, keepdim=True)
    m = torch.gather(blk, -1, absb.argmax(dim=-1, keepdim=True))  # argmax 返回首个最大值，对应参考的严格小于
    # 参考实现的 max 初始化为 +0.0，且仅在严格大于时更新：全零块无论零的符号都得 d = +0.0/−8 = −0.0。
    # gguf.numpy 直接取元素值，全 −0.0 块会得 +0.0，与参考不一致；本实现以参考为准。
    m = torch.where(amax > 0, m, torch.zeros_like(m))
    d = m / -8.0
    xi = _finite_or_zero((blk * _inv(d) + 8.5).trunc()).clamp(0, 15).to(torch.uint8).reshape(rows, nb, 2, 16)
    lo, hi = xi[..., 0, :], xi[..., 1, :]  # 元素 0..15 存低半字节，16..31 存高半字节
    nibbles = (lo | (hi << 4)).reshape(rows, nb * 16)
    return Q4Blocks(d.to(torch.float16).view(torch.int16).reshape(rows, nb), nibbles)


def dequantize_q8_0(blocks: Q8Blocks, inner: int | None = None) -> torch.Tensor:
    rows, nb = blocks.d_bits.shape
    d = blocks.d_bits.view(torch.float16).to(torch.float32).unsqueeze(-1)
    out = blocks.q.reshape(rows, nb, QK).to(torch.float32) * d
    return out.reshape(rows, nb * QK if inner is None else inner)


def dequantize_q4_0(blocks: Q4Blocks) -> torch.Tensor:
    rows, nb = blocks.d_bits.shape
    d = blocks.d_bits.view(torch.float16).to(torch.float32).unsqueeze(-1)
    nib = blocks.nibbles.reshape(rows, nb, 16)
    lo = (nib & 0x0F).to(torch.float32) - 8.0
    hi = (nib >> 4).to(torch.float32) - 8.0
    return (torch.cat([lo, hi], dim=-1) * d).reshape(rows, nb * QK)


def fake_quant(w: torch.Tensor, target: str) -> torch.Tensor:
    """无梯度的伪量化：F16 组只做 F16 舍入；Q8/Q4 为 dequant(quant(fp16_round(w)))。"""
    _check(w, target)
    if target == "f16":
        return fp16_round(w)
    with torch.no_grad():
        if target == "q8_0":
            return dequantize_q8_0(quantize_q8_0(w))
        return dequantize_q4_0(quantize_q4_0(w))


def to_bytes(blocks: Q8Blocks | Q4Blocks, target: str) -> bytes:
    """按 ggml 行主序落盘布局序列化：每行 nb 块，每块 [2 B F16 尺度][32 B int8 | 16 B 半字节]。"""
    d = blocks.d_bits.detach().cpu().reshape(-1).view(torch.uint8).reshape(-1, 2)
    if target == "q8_0":
        payload = blocks.q.detach().cpu().reshape(-1, QK).view(torch.uint8)
    elif target == "q4_0":
        payload = blocks.nibbles.detach().cpu().reshape(-1, 16)
    else:
        raise ValueError(f"to_bytes 不支持 {target!r}")
    return torch.cat([d, payload], dim=1).reshape(-1).numpy().tobytes()


class _STE(torch.autograd.Function):
    """直通估计：前向返回反量化值（逐位），反向把梯度原样传给主权重。

    不用 README §4 的 `W + stop_gradient(dequant(quant(W)) − W)`：该式前向值经两次舍入可差 1 ulp，
    不满足同节"前向实际值须与反量化值核对"。梯度语义相同。
    """

    @staticmethod
    def forward(ctx, w: torch.Tensor, snapped: torch.Tensor) -> torch.Tensor:
        return snapped

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, None


def fake_quant_ste(w: torch.Tensor, target: str, snapped: torch.Tensor | None = None) -> torch.Tensor:
    """带 STE 的伪量化：前向逐位等于 fake_quant(w)，反向恒等。snapped 可传入已缓存的反量化值。"""
    if snapped is None:
        snapped = fake_quant(w.detach(), target)
    return _STE.apply(w, snapped)


def forward_value_check(w: torch.Tensor, target: str) -> bool:
    return torch.equal(fake_quant_ste(w, target), fake_quant(w.detach(), target))


def check_act_mode(act_mode: str) -> None:
    if act_mode not in ACT_MODES:
        raise ValueError(f"未知激活模式 {act_mode!r}，可选 {ACT_MODES}")


def fake_quant_act(x: torch.Tensor, weight_target: str, *, validate: bool = False) -> torch.Tensor:
    """按权重目标类型模拟 ggml CPU 对矩阵乘输入的处理（无梯度）：
    f16 → F16 舍入（vec_dot_f16 为 F16 操作数、FP32 乘加）；q8_0 / q4_0 → q8_0_act_round（动态 Q8_0）。
    激活直接读取 FP32。validate=True 时另拒绝非有限值（会同步设备，仅供单测与预检；
    训练热路径由损失与梯度范数的有限性检查兜底）。
    """
    if weight_target not in TARGETS:
        raise ValueError(f"未知目标类型 {weight_target!r}，可选 {TARGETS}")
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float32:
        raise TypeError(f"激活须为 float32 张量，实得 {type(x)} {getattr(x, 'dtype', None)}")
    if validate and not torch.isfinite(x).all():
        raise ValueError("激活含非有限值")
    return fp16_round(x) if weight_target == "f16" else q8_0_act_round(x)


def fake_quant_act_ste(x: torch.Tensor, weight_target: str) -> torch.Tensor:
    """带 STE 的激活伪量化：前向逐位等于 fake_quant_act(x, weight_target)，反向对输入恒等。"""
    return _STE.apply(x, fake_quant_act(x.detach(), weight_target))
