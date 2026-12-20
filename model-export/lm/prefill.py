"""Prompt Prefill（阶段⑤'）导出模块：base_lm + residual_lm 全序列因果前向。

逻辑逐行对齐 VoxCPM1.5 voxcpm.py 的 _generate_with_prompt_cache（L608-748，
输入拼接）与 _inference prefill 段（L757-854）：

    feat_embed     = enc_to_lm_proj(feat_encoder(feat))            # [B,T,1024]
    text_embed     = base_lm.embed_tokens(text_token) * scale_emb  # scale_emb=1.0（use_mup=False）
    combined_embed = text_mask·text_embed + feat_mask·feat_embed   # 逐位置互斥回混
    enc_raw, kv    = base_lm(combined_embed, is_causal=True)       # 全序列因果
    base_lm.kv_cache.fill_caches(kv)                               # [2,24,B,2,T,64]
    enc            = fsq(enc_raw)·feat_mask + enc_raw·text_mask    # fsq 全位置后按 mask 回混
    lm_hidden      = enc[:, -1]                                    # DiT 条件（末位为音频位）
    residual_in    = enc + feat_mask·feat_embed                    # 仅音频位加 feat_embed
    res_raw, rkv   = residual_lm(residual_in, is_causal=True)
    residual_lm.kv_cache.fill_caches(rkv)                          # [2,8,B,2,T,64]
    residual_hidden= res_raw[:, -1]

prefill 完成后两套 KV cache 的 current_length = T_prefill，AR 单步从
position T_prefill 起继续（kv_cache.step() 返回 T_prefill）。

组合式设计（无自有参数）：复用 BaseLMStep（③，含 embed_tokens）、
ResidualLMStep（④）、FeatureEncoderStep（⑤）；全序列前向复用
lm/minicpm.py 新增的 MiniCPMModel.forward。流式上下文补丁
（context_patches）口径对齐 voxcpm.py L817-824（streaming_prefix_len=3）。
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from .config import LmConfig
from .lm import BaseLMStep
from .residual import ResidualLMStep

if TYPE_CHECKING:
    # 仅用于类型标注：feat.encoder 在运行期由 from_weights 局部导入（避免循环依赖）
    from feat.encoder import FeatureEncoderStep

# voxcpm.py _generate_with_prompt_cache 的 streaming_prefix_len 默认值：
# prompt 尾 (streaming_prefix_len - 1) 个 patch 作为流式解码初始上下文
STREAMING_PREFIX_LEN = 3


def build_prefill_inputs(
    text_token_ids: list[int] | torch.Tensor,
    prompt_audio_feat: torch.Tensor,
    audio_start_token: int | None = None,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """拼接 prefill 输入（逐行对齐 voxcpm.py L654-689）。

    text_token_ids:   tokenize(prompt_text + target_text) 的 id 序列（无 BOS）
    prompt_audio_feat: [T_a, P, 64] 参考音频 latent patch（P=patch_size，T_a=0 表示无 prompt）

    返回 dict：
        text_token [1,T] int64  = ids + [audio_start] + zeros(T_a)
        feat       [1,T,P,64]   = zeros(L+1,P,64) ⊕ prompt_feat
        text_mask  [1,T]         = [1]*(L+1) + [0]*T_a（含 audio_start 位）
        feat_mask  [1,T]         = 1 - text_mask
        text_length / audio_length / t_prefill 标量
    """
    if isinstance(text_token_ids, torch.Tensor):
        text_token_ids = text_token_ids.tolist()
    if audio_start_token is None:
        audio_start_token = LmConfig().audio_start_token

    ids = torch.tensor(text_token_ids, dtype=torch.long)
    start = torch.tensor([audio_start_token], dtype=ids.dtype)
    audio_length = int(prompt_audio_feat.size(0))
    text_length = ids.numel() + 1  # 含 audio_start_token 位（对齐 voxcpm.py text_length）

    text_pad = torch.zeros(audio_length, dtype=torch.int32)
    text_token = torch.cat([ids, start, text_pad.to(ids.dtype)])

    feat = torch.cat(
        [
            torch.zeros(text_length, prompt_audio_feat.size(1), prompt_audio_feat.size(-1)),
            prompt_audio_feat.to(torch.float32),
        ],
        dim=0,
    )
    text_mask = torch.cat([torch.ones(text_length), torch.zeros(audio_length)]).type(torch.int32)
    feat_mask = 1 - text_mask

    return {
        "text_token": text_token.unsqueeze(0).to(device),
        "feat": feat.unsqueeze(0).to(device),
        "text_mask": text_mask.unsqueeze(0).to(device),
        "feat_mask": feat_mask.unsqueeze(0).to(device),
        "text_length": text_length,
        "audio_length": audio_length,
        "t_prefill": text_length + audio_length,
    }


@dataclass
class PrefillResult:
    """PromptPrefill.forward 的全部中间量与末位状态（供对拍与 AR 循环使用）。"""

    t_prefill: int
    text_length: int
    audio_length: int
    scale_emb: float

    feat_embed: torch.Tensor        # [1,T,1024] enc_to_lm_proj(feat_encoder(feat))
    combined_embed: torch.Tensor    # [1,T,1024] base_lm 全序列输入
    enc_outputs_raw: torch.Tensor   # [1,T,1024] base_lm 末层 norm 输出（fsq 前）
    enc_outputs: torch.Tensor       # [1,T,1024] fsq 全位置计算后按 mask 回混
    lm_hidden: torch.Tensor         # [1,1024]   enc_outputs[:, -1]（DiT 条件）
    residual_inputs: torch.Tensor   # [1,T,1024] enc_outputs + feat_mask·feat_embed
    residual_outputs: torch.Tensor  # [1,T,1024] residual_lm 末层 norm 输出
    residual_hidden: torch.Tensor   # [1,1024]   residual_outputs[:, -1]

    prefix_feat_cond: torch.Tensor            # [1,P,64] feat[:,-1]（DiT 首帧 cond，[b,p,d] 口径）
    context_patches: torch.Tensor | None      # [1,C,P,64] C=min(2,T_a)，流式 VAE 上下文；T_a=0 时 None


class PromptPrefill(nn.Module):
    """阶段⑤' 导出单元：组合 ③④⑤ 单步模块 + 全序列因果前向 + KV 灌装。

    不持有新权重；prefill 后 base/residual 两套 StaticKVCache 的
    current_length = T_prefill，可直接续接 forward_step 单步循环。
    """

    def __init__(
        self,
        base: BaseLMStep,
        residual: ResidualLMStep,
        feat: "FeatureEncoderStep",
        config: LmConfig,
    ):
        super().__init__()
        self.base = base
        self.residual = residual
        self.feat = feat
        self.config = config

    @classmethod
    def from_weights(
        cls,
        weights_dir: str | Path,
        config: LmConfig | None = None,
        device: str = "cpu",
    ) -> "PromptPrefill":
        from feat.encoder import FeatureEncoderStep

        if config is None:
            config = LmConfig()
        model = cls(
            base=BaseLMStep.from_weights(weights_dir, config, device),
            residual=ResidualLMStep.from_weights(weights_dir, config, device),
            feat=FeatureEncoderStep.from_weights(weights_dir, device=device),
            config=config,
        )
        return model

    def setup_caches(
        self,
        batch_size: int = 1,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """分配两套静态定长 KV cache（base [2,24,…] / residual [2,8,…] 独立）。"""
        self.base.setup_cache(batch_size, device, dtype)
        self.residual.setup_cache(batch_size, device, dtype)

    @property
    def t_prefill(self) -> int:
        assert self.base.base_lm.kv_cache is not None, "先调用 setup_caches()"
        return self.base.base_lm.kv_cache.current_length

    @torch.no_grad()
    def forward(
        self,
        text_token: torch.Tensor,
        text_mask: torch.Tensor,
        feat: torch.Tensor,
        feat_mask: torch.Tensor,
    ) -> PrefillResult:
        """Prefill 九步（逐行对齐 voxcpm.py L757-854）。

        text_token [B,T] int64 / text_mask、feat_mask [B,T] / feat [B,T,P,64]（P=patch_size）。
        """
        B, T, P, D = feat.shape
        assert self.config.max_length >= T, f"prefill 序列长 {T} > KV 容量 {self.config.max_length}"

        # ① feat_embed = enc_to_lm_proj(feat_encoder(feat))
        feat_embed = self.feat.feat_encoder(feat)  # [B,T,1024]
        feat_embed = self.feat.enc_to_lm_proj(feat_embed)

        # ② scale_emb（use_mup=False → 1.0，config 的 12 不生效）
        scale_emb = self.config.scale_emb if self.config.use_mup else 1.0
        text_embed = self.base.base_lm.embed_tokens(text_token) * scale_emb  # [B,T,1024]

        # ③ 逐位置互斥回混
        combined_embed = text_mask.unsqueeze(-1) * text_embed + feat_mask.unsqueeze(-1) * feat_embed

        # DiT 首帧 cond 与流式上下文（对齐 L809-824，audio_patch_count=0 守卫）
        prefix_feat_cond = feat[:, -1, ...]  # [B,P,D]
        audio_patch_count = int(feat_mask.sum().item())
        context_patches = None
        if audio_patch_count > 0:
            context_len = min(STREAMING_PREFIX_LEN - 1, audio_patch_count)
            context_patches = feat[:, -context_len:, :, :]

        # ④⑤ base_lm 全序列因果前向 + KV 灌装
        enc_outputs_raw, kv_cache_tuple = self.base.base_lm(combined_embed, is_causal=True)
        self.base.base_lm.kv_cache.fill_caches(kv_cache_tuple)

        # ⑥ fsq 全位置计算后按 mask 回混（音频位 fsq、文本位原值）
        feat_mask_3d = feat_mask.unsqueeze(-1)
        text_mask_3d = text_mask.unsqueeze(-1)
        fsq_outputs = self.base.fsq_layer(enc_outputs_raw)
        enc_outputs = fsq_outputs * feat_mask_3d + enc_outputs_raw * text_mask_3d

        # ⑦ 末位 hidden（末位为音频位 → fsq 后值）
        lm_hidden = enc_outputs[:, -1, :]

        # ⑧ residual_lm：输入 = enc_outputs + feat_mask·feat_embed（仅音频位加）
        residual_inputs = enc_outputs + feat_mask_3d * feat_embed
        residual_outputs, residual_kv_cache_tuple = self.residual.residual_lm(
            residual_inputs, is_causal=True
        )
        self.residual.residual_lm.kv_cache.fill_caches(residual_kv_cache_tuple)
        residual_hidden = residual_outputs[:, -1, :]

        return PrefillResult(
            t_prefill=T,
            text_length=int(text_mask.sum().item()),
            audio_length=audio_patch_count,
            scale_emb=scale_emb,
            feat_embed=feat_embed,
            combined_embed=combined_embed,
            enc_outputs_raw=enc_outputs_raw,
            enc_outputs=enc_outputs,
            lm_hidden=lm_hidden,
            residual_inputs=residual_inputs,
            residual_outputs=residual_outputs,
            residual_hidden=residual_hidden,
            prefix_feat_cond=prefix_feat_cond,
            context_patches=context_patches,
        )
