"""Feature Encoder 导出模块：feat_encoder（VoxCPMLocEnc）+ enc_to_lm_proj 一个整体。

逻辑对齐 VoxCPM1.5 voxcpm/modules/locenc/local_encoder.py 与 AR 循环调用口径：
    curr_embed = enc_to_lm_proj(feat_encoder(pred_feat.unsqueeze(1)))  # [B,1,1024]
    curr_embed_step = curr_embed[:, 0, :]                              # ③④ 的单步输入

feat_encoder 内部（原 local_encoder.py forward 逐行对齐）：
    in_proj(64→1024, bias) → 每个 patch 内序列最前拼 special_token（P→P+1）
    → (B*T, P+1, C) 展开 → 8 层非因果 MiniCPMDecoderLayer（无 KV cache）
    → 取 position 0（special token 位置）→ [B, T, 1024]

内部 Transformer 与 DiT 骨干同构（同一 8 层非因果 MiniCPMModel，键名
feat_encoder.encoder.layers.N.* / feat_encoder.encoder.norm.weight 与
checkpoint 天然一致），直接复用 dit.minicpm（DiT 对拍已 bit 级验证）。

与参考实现的差异：
- 权重从本仓导出的 unified.safetensors 加载（from_weights）；
- reshape 替代 einops.rearrange（数值等价，少一个依赖）；
- 推理仓用途，forward_step 包裹 torch.no_grad。
"""

from pathlib import Path

import torch
from dit.config import DitConfig
from dit.minicpm import MiniCPMModel
from safetensors.torch import load_file
from torch import nn

from .config import EncConfig


class VoxCPMLocEnc(nn.Module):
    """阶段⑤导出单元之 feat_encoder：patch → patch 级特征 [B, T, 1024]。"""

    def __init__(self, config: EncConfig | None = None):
        if config is None:
            config = EncConfig()
        super().__init__()
        self.config = config

        # 与 checkpoint 键名层级一致：feat_encoder.special_token / in_proj / encoder.*
        self.special_token = nn.Parameter(torch.randn(1, 1, 1, config.hidden_size))
        self.in_proj = nn.Linear(config.in_dim, config.hidden_size, bias=True)
        # 8 层非因果 MiniCPMModel（DitConfig 默认值即 encoder_config 口径）
        self.encoder = MiniCPMModel(DitConfig(num_hidden_layers=config.num_hidden_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, P, D]（T 个 patch，每 patch P 帧 latent）→ [B, T, 1024]。

        与原实现一致：in_proj → 拼 special_token 到 patch 内最前 →
        (B*T, P+1, C) 展开 → 非因果 encoder → 取 position 0（special token
        位置）→ reshape 回 [B, T, C]。AR 单步时 T=1（输入 [B,1,P,D]）。
        """
        B, T, P, _ = x.shape
        x = self.in_proj(x)  # [B,T,P,C]
        special_tokens = self.special_token.expand(B, T, 1, -1)
        x = torch.cat([special_tokens, x], dim=2)  # [B,T,P+1,C]
        x = x.reshape(B * T, P + 1, -1)  # (b t) p c
        outputs = self.encoder(x)  # 非因果全序列 [B*T, P+1, C]
        cls_output = outputs[:, 0, :]  # special token 位置
        return cls_output.reshape(B, T, -1)  # [B,T,C]


class FeatureEncoderStep(nn.Module):
    """阶段⑤导出单元：feat_encoder + enc_to_lm_proj，产出 LM 单步输入。"""

    def __init__(self, config: EncConfig | None = None):
        if config is None:
            config = EncConfig()
        super().__init__()
        self.config = config

        self.feat_encoder = VoxCPMLocEnc(config)
        self.enc_to_lm_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    # ------------------------------------------------------------------ 权重
    # unified.safetensors 中的两个前缀（原样保留，键名与模块层级一致）
    WEIGHT_PREFIXES = ("feat_encoder.", "enc_to_lm_proj.")

    def load_weights(self, path: str | Path) -> None:
        """从统一权重文件（unified.safetensors）加载，fp32。"""
        full = load_file(str(path), device="cpu")
        sd = {k: v for k, v in full.items() if k.startswith(self.WEIGHT_PREFIXES)}
        assert sd, f"{path} 中无 feat_encoder.*/enc_to_lm_proj.* 键"
        self.load_state_dict(sd, strict=True)

    @classmethod
    def from_weights(
        cls,
        weights_dir: str | Path,
        config: EncConfig | None = None,
        device: str = "cpu",
    ) -> "FeatureEncoderStep":
        model = cls(config)
        model.load_weights(Path(weights_dir) / "unified.safetensors")
        model.to(device=device, dtype=torch.float32)
        model.eval()
        return model

    # ------------------------------------------------------------------ 前向
    @torch.no_grad()
    def forward_step(self, pred_feat: torch.Tensor) -> torch.Tensor:
        """AR 单步：上一步预测的 latent patch → LM 输入 embedding。

        pred_feat: [B, P, 64]（一个 patch，P=patch_size=4 帧 × feat_dim=64；
                   与 DiT 输出 latent [B,64,P] 差一次 transpose）
        返回: curr_embed [B, 1024]（= enc_to_lm_proj(feat_encoder(...))[:,0,:]）

        端上胶水（不导出）：pred_feat 来自② 当帧采样结果的 transpose，
        Prefill 时 T>1（参考音频全部 patch），取 [:,0,:] 的口径不变。
        """
        curr_embed = self.enc_to_lm_proj(self.feat_encoder(pred_feat.unsqueeze(1)))
        return curr_embed[:, 0, :]
