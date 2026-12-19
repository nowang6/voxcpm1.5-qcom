# cfg-distill 迁移改动审查（2026-12-19）

审查对象是工作区未提交的 `cfg-distill/` 改动：VoxCPM1.5 代码迁移、`prepare_tts_data.py` 子集模式、`build_k12_manifest.py`。五项均已处理，见文末验证结果。配置默认值、子集键口径、教师冻结顺序等已核对项见文末。

| 编号 | 严重度 | 位置 | 问题 | 状态 |
|---|---|---|---|---|
| 1 | 中 | [precompute_dit_conditions.py:149-158](../cfg-distill/scripts/precompute_dit_conditions.py) | 续跑行数估算的安全方向与注释相反，低估计会漏行 | 已处理 |
| 2 | 中 | [test_distill_inference.py:58](../cfg-distill/scripts/test_distill_inference.py)、[train_voxcpm_distill.py:288](../cfg-distill/scripts/train_voxcpm_distill.py)、[gen_cv3_audio.py:14](../cfg-distill/scripts/gen_cv3_audio.py)、[README.md:189](../cfg-distill/README.md) | 默认路径 `cfg_single_v1` 不存在，实际权重目录是 `k12_single_v1` | 已处理 |
| 3 | 中低 | [prepare_tts_data.py:604-608](../cfg-distill/scripts/prepare_tts_data.py) | `_mode.json` 不区分冒烟与全量，docstring 却声称会拒绝混用 | 已处理 |
| 4 | 低 | [prepare_tts_data.py:600-601](../cfg-distill/scripts/prepare_tts_data.py) | 子集模式分批传 `--datasets` 在末尾报错并留下悬空清单 | 已处理 |
| 5 | 低 | [test_distill_inference.py:72](../cfg-distill/scripts/test_distill_inference.py) | `--prompt_wav` 与 `--prompt_text` 只给一个时静默忽略 | 已处理 |

## 问题明细

### 1. 续跑估算方向反了

注释称"少估 → 只会重复、不会跳过"。实际相反：`need` 低估使 `cum` 偏小，循环多跳过行，这些行未提交的 patch 被整行丢弃；高估才是只重复。

用 `/data/models/VoxCPM1.5/audiovae.pth` 实测：7057 个采样点编码出 5 帧，目标段实际 2 个 patch，但 `round(7057/44100, 3) = 0.16`，`ceil(0.16 × 25 / 4) = 1`。当时长舍入回 patch 边界时，按舍入值向上取整会低估。原审查按均匀分布推测的漏行数不能代表实际语料，实测见文末。

修复后按 `ceil((duration + 0.0005) × vae_fps / patch_size)` 估算。清单时长四舍五入到毫秒，加半毫秒取上界，避免每行固定多计一个 patch。缺少有效时长时停止跳行。末尾不足一块的数据与 `__done__` 一起提交，防止中断后按整块计数。

### 2. 默认权重路径不存在

`/data/models/voxcpm1.5-0.5b-distill/` 下只有 `k12_single_v1/`（含 `final/model.safetensors`），`cfg_single_v1/` 不存在。`test_distill_inference.py` 按默认值运行在 `load_file` 处 FileNotFoundError；`train_voxcpm_distill.py` 默认 `--save_path` 会新开目录而不是续训 `k12_single_v1`。README 第 139 行显式传的 `k12_single_v1` 正确，默认值和第 189 行没同步。

训练保存目录、推理默认权重及脚本和 README 示例已统一到 `k12_single_v1`。CV3 的旧路径只出现在示例，默认仍跑教师基线，指定 `--dit-weights` 后才跑学生。

### 3. 护栏不拦截冒烟与全量混用

`mode` 字典只有 `mode / subset_manifest / target_sr`，没有 `max_per_dataset`。`--max_per_dataset 50` 冒烟后对同一 `--out_dir` 跑全量，`_mode.json` 不拒绝，冒烟写的 `_partial`（每 shard ≤ 50 行）被当作已完成分片加载，全量清单静默缺行。旧 docstring 的"否则 partial checkpoint 会把半量当完成"是准确的，新版换成了错误的安全承诺。

已将 `max_per_dataset` 纳入模式检查。旧子集记录按强制不限量兼容，旧 `full` 记录缺少上限时拒绝混用。

### 4. 子集模式不能分批

注释说"允许分批传不同的 `--datasets`"，但子集模式下 `write_subset_manifests` 按源清单（含全部数据集）检查 wav 存在性，第一批跑完即因其他集 wav 未生成而 FileNotFoundError，且 `train/val.jsonl` 已写出、含不存在路径。`_partial` 不受损。

已在创建目录前检查目标与参考音频所属的数据集是否齐全。所有清单暂存到临时目录，全部 WAV 存在后才替换正式文件。

### 5. 克隆参数不成对时静默

`if args.prompt_wav and args.prompt_text` 只给其一时不报错、不克隆，与"成对"的 help 不符。已在加载模型前用 `parser.error` 拒绝单边参数和空值。

## 已核对无问题

- `AudioVAEConfig` / `VoxCPMConfig` 新默认值与 `/data/models/VoxCPM1.5/config.json` 逐项一致：8 层、patch 4、`max_length` 8192、VAE 五级参数、44100 Hz。
- `build_k12_manifest.py` 的 `chunks[行号] ↔ id` 映射：`k12_tts_input.json` 246,156 条全部满足 `id == 行号`，`k12_tts_chunks_clean.jsonl` 同为 246,156 行。97,777 个 wav 抽样 900 个全为 44.1 kHz mono PCM16、无截断，最新文件距今 3.4 天。
- `train_voxcpm_distill.py` 的 `requires_grad` 过滤：教师在优化器构建前已挂到 student 并冻结，过滤正确且必要。
- 子集键的 `_safe_name` 在 `load_subset_keys` / `_in_subset` / `_wav_path` 三处口径一致，含 vctk 带 shard 前缀的 uttid。
- `_open_tar_stream` 嵌套 with 关闭顺序正确；`_run_precompute_loop.sh` 用 `OUT="$OUT" check_done` 内联传参，不依赖 export。
- `utils.load_audio` 换 soxr 后 float32 进出、`(1, T)` 形状不变；`cfg-distill/` 内无残留 torchaudio、16000、0.5B 路径引用。

## 修复后验证（2026-12-19）

- 在 `cfg-distill/` 激活 uv 环境后运行 `python -m unittest discover -s tests -v`，5 项通过。覆盖续跑边界、提示参数、冒烟上限、遗漏参考数据集、缺 WAV 时的清单保护和旧子集续跑。
- 逐条读取 K12 训练集 93,542 个 WAV 头，按每 patch 7,056 个采样点核对，共 3,663,405 个 patch。旧公式低估 2 条，新公式低估 0 条，累计多估 1,252 个 patch。这是全清单估算偏差，实际重复量取决于中断位置。
- 临时 LMDB 预置 1 个 patch，使用 7,057 个采样点的 WAV、清单时长 0.160 秒、`--block 1` 在 CUDA 上续跑预计算。教师实际生成并追加 2 个 patch，未跳行。
- 确认 `k12_single_v1/latest.pt` 和 `final/model.safetensors` 存在。用 K12 提示音频和转写运行 `test_distill_inference.py`，默认学生权重加载 `missing=0 unexpected=0`，教师与学生均生成音频。未重训、未跑完整 CV3 评测，未改写现有训练数据或模型。
