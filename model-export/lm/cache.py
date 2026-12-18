"""静态定长 KV cache，逻辑逐行对齐 VoxCPM-0.5B minicpm4/cache.py。

buffer 形状 [2, L, B, nkv, max_len, head_dim]（base_lm: [2,24,1,2,4096,64]），
单步前向 in-place scatter 到 position_id 后对全槽位做带 mask 的 SDPA；
属性名（kv_cache / current_length）与原实现保持一致，便于对拍时
两侧共用同一套灌入/检查逻辑。
"""


import torch


class StaticKVCache:
    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        dim_kv_head: int,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        max_length: int = 8192,
    ):
        self.max_length = max_length
        self.num_layers = num_layers

        self.kv_cache = torch.zeros(
            2,
            num_layers,
            batch_size,
            num_kv_heads,
            max_length,
            dim_kv_head,
            device=device,
            dtype=dtype,
        )
        self.current_length = 0

    def get_layer_cache(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.kv_cache[0, layer_idx], self.kv_cache[1, layer_idx]

    def step(self) -> int:
        if self.current_length >= self.max_length:
            raise ValueError("KV cache is full")

        ret = self.current_length
        self.current_length += 1
        return ret

    def fill_caches(self, kv_caches: list[tuple[torch.Tensor, torch.Tensor]]):
        """prefill 输出灌入：buffer 清零后拷贝到 [:current_length] 并置长度。

        kv_caches: 每层 (k, v)，形状各 [B, nkv, T, head_dim]。
        """
        self.current_length = kv_caches[0][0].size(2)
        self.kv_cache.zero_()
        for i in range(self.num_layers):
            self.kv_cache[0, i, :, :, : self.current_length, :] = kv_caches[i][0]
            self.kv_cache[1, i, :, :, : self.current_length, :] = kv_caches[i][1]
