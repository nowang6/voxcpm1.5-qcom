"""读取主机同源 GGUF 的影子权重策略，只访问元数据和张量目录。"""

import sys

from gguf import GGUFReader


def profile(reader: GGUFReader) -> str:
    fields = reader.fields
    if fields["general.architecture"].contents() != "voxcpm-unified":
        raise ValueError("需要 VoxCPM 统一 GGUF")
    layers = fields["voxcpm_dit_config_num_hidden_layers"].contents()
    if layers != 8 or fields["voxcpm_dit_config_patch_size"].contents() != 4:
        raise ValueError("需要 VoxCPM1.5 GGUF（DiT 8 层，patch 4）")
    keep = fields.get("quantize.keep_f16")
    protected = bool(keep and keep.contents())
    if fields["general.file_type"].contents() == 1:
        return "off"
    if not fields["voxcpm_dit_config_use_distill"].contents():
        return "off" if protected else "official"

    dit = {t.name: t.tensor_type.name for t in reader.tensors if t.name.startswith("dit.")}
    expected = {
        f"dit.decoder.layers.{i}.mlp.{proj}_proj.weight"
        for i in range(1, layers)
        for proj in ("gate", "up", "down")
    }
    if not dit:
        raise ValueError("无法识别蒸馏 DiT")
    if all(t == "F16" for t in dit.values()):
        return "off"
    if {n for n, t in dit.items() if t != "F16"} != expected or any(dit[n] != "Q8_0" for n in expected):
        raise ValueError("蒸馏 DiT 不符合在役 Q8_0 重排布局")
    if protected:
        return "dit-only" if "dit" not in keep.contents().split(",") else "off"
    return f"distill-{len(expected)}"


if __name__ == "__main__":
    print(profile(GGUFReader(sys.argv[1])))
