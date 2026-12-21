"""按模块读取 VoxCPM1.5 的统一权重。"""

from pathlib import Path

import torch
from safetensors import safe_open


def read_weights(
    path: str | Path, prefixes: str | tuple[str, ...], *, strip_prefix: bool = False
) -> dict[str, torch.Tensor]:
    """只读取指定模块的张量。独立加载 DiT 或解码器时去掉单一外层前缀。"""
    prefix = ""
    if strip_prefix:
        if not isinstance(prefixes, str):
            raise ValueError("去除前缀时只能指定一个模块")
        prefix = prefixes
    with safe_open(str(path), framework="pt", device="cpu") as f:
        state = {
            key.removeprefix(prefix): f.get_tensor(key)
            for key in f.keys()  # noqa: SIM118 — safe_open 通过 keys() 列出张量
            if key.startswith(prefixes)
        }
    if not state:
        raise ValueError(f"{path} 中无前缀为 {prefixes} 的权重")
    return state


def detect_use_distill(weights_dir: str | Path) -> bool:
    """从统一权重文件头判断是否含蒸馏版的 CFG 投影。"""
    path = Path(weights_dir) / "unified.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return "dit.cfg_mlp.linear_1.weight" in f.keys()  # noqa: SIM118 — safe_open 未实现 __contains__
