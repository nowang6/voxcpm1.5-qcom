"""固定录制的 pred_feat，跟踪整段 FSQ 潜变量和 mu。仅作诊断，L1 仍使用 prefill.npz。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from validate_prefill_q4_0 import (
    build_prefill,
    enc_config_from_gguf,
    lm_config_from_gguf,
    load_prefill_state_dict,
)

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def replay(path, inputs, patches, device):
    sd, _, _, reader = load_prefill_state_dict(str(path))
    config = lm_config_from_gguf(reader)
    enc = enc_config_from_gguf(reader)
    if patches.shape[1:] != (reader.fields["voxcpm_dit_config_patch_size"].contents(), enc.in_dim):
        raise ValueError(f"{path} 与录制的 pred_feat 形状不匹配")
    model = build_prefill(sd, config, device, enc)
    del sd, reader
    model.setup_caches(batch_size=1, device=device)
    model.forward(**inputs)

    cells, outputs, mus = [], [], []

    def capture(_module, args):
        cells.append(args[0].clone())

    # 最后一帧已停止，没有下一次 LM 更新。以同批 lm_steps.position 的长度为准。
    with model.base.fsq_layer.out_proj.register_forward_pre_hook(capture):
        for patch in patches:
            embed = model.feat.forward_step(patch.unsqueeze(0))
            pos = model.base.base_lm.kv_cache.step()
            if model.residual.residual_lm.kv_cache.step() != pos:
                raise ValueError("双 KV 位置不一致")
            position = torch.tensor([pos], device=device)
            hidden = model.base.forward_step(embed, position)["fsq_hidden"]
            outputs.append(hidden)
            mus.append(model.residual.forward_step(hidden, embed, position)["mu"])
    return tuple(torch.cat(seq).cpu() for seq in (cells, outputs, mus))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp16", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, nargs="+", required=True)
    parser.add_argument("--mock", type=Path, default=ROOT / "assets/mock")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with np.load(args.mock / "prefill.npz") as pf, np.load(args.mock / "lm_steps.npz") as steps:
        inputs = {
            key: torch.as_tensor(pf[key], dtype=torch.long if key == "text_token" else torch.float32,
                                 device=args.device).unsqueeze(0)
            for key in ("text_token", "text_mask", "feat", "feat_mask")
        }
        t = inputs["feat"].shape[1]
        n = len(steps["position"])
        if not n or not np.array_equal(steps["position"].reshape(-1), np.arange(t, t + n)):
            raise ValueError("录制的单步位置与 prefill 不衔接")
        patches = steps["pred_feat"]
        if len(patches) < n:
            raise ValueError("录制的 pred_feat 不足")
        patches = torch.as_tensor(patches[:n], dtype=torch.float32, device=args.device)

    ref = replay(args.fp16, inputs, patches, args.device)
    print(f"device={args.device} T={t} steps={n} FSQ dim={ref[0].shape[-1]}")
    for path in args.gguf:
        cells, hidden, mu = replay(path, inputs, patches, args.device)
        flips = (cells != ref[0]).sum(dim=-1)
        cos = torch.nn.functional.cosine_similarity(mu.double(), ref[2].double(), dim=-1)
        if not all(torch.isfinite(x).all() for x in (*ref, cells, hidden, mu, cos)):
            raise ValueError(f"{path} 含非有限值")
        print(f"{path.name} flips={flips.sum()}/{cells.numel()} worst_flips={flips.max()} "
              f"hidden_max_abs={(hidden - ref[1]).abs().max():.6f} "
              f"mu_mean_cos={cos.mean():.8f} mu_min_cos={cos.min():.8f}", flush=True)


if __name__ == "__main__":
    main()
