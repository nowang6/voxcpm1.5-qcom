# 代码评审问题记录（2026-12-22）

## 修复复核（2026-12-22）

13 项均已处理。下方保留原评审内容和当时的行号。

| 编号 | 核查结论与处理 |
|---|---|
| 1、3、4 | 文件名回退与迁移共用名称转换。P 布局 `fsq_lm10` 默认仍三开关全关，可显式开启 DiT MLP 重排并检查 21 个 Q8_0。默认策略优先按末尾 `-q4_0` 识别，官方保留 F16 的实验关闭影子。主机缺少模型时只验证了配置分支，主机 L4 本身需要 GGUF。 |
| 2、10 | 官方和 CFG 实验共用输出守卫，保护统一权重、GGUF 与开环参考，拒绝跨模式覆盖和别名绕过。CLI 参数冲突统一退出 2。 |
| 5 | 恢复按来源设置 `general.name`，补充 `--model-name` 说明。原 README 已有显式参数示例，但示例名称与 P-smoke 归档不同。CFG 学生 FP16 重导出逐字节一致。P-smoke 缺少本机统一权重，从已有 FP16 重量化后逐字节一致，SHA256 与归档 `f16c163a…` 相符。 |
| 6、7、8、11、13 | 旧名可推导同源 FP16。迁移默认开环参考和配对 JSON，冲突时保留两份文件。移除旧工程目录链接与忽略规则，仍迁移旧 runs。临时目录回归见 [test_model_paths.sh](scripts/test_model_paths.sh)。 |
| 9 | 类型和直方图共用矩阵展开规则。保留独立 QA 判据，以微型 GGUF 对照 C++ 实际选中的七种投影，避免量化器自己提供验收答案。 |
| 12 | [默认文件名](config/model-defaults.env)供 Shell、Python 和 CMake 读取。历史记录、命令示例与独立测试样例保留具体文件名。 |

主机通过全量 lint、推理 30 项、导出 184 项、量化 7 项 CTest、58 项 Python 和 17 项集成测试、QAT 伪量化 27 项。用旧链接运行 `dit_fsq_lm10` 的 L0～L2 通过，同一模型三影子关闭的主机 L4 通过，首帧 mu cos 0.999373，141 帧正常停止。未上板，默认 `q4_0` 原验收结论不变。

## 原评审记录

对当时工作区 diff 的评审结果：共 13 项，按严重程度排序。正确性问题均已针对实际仓库机械验证（`qc_env.sh` 回退行为经 bash 固定夹实测、DiT 布局从真实 GGUF 读取、迁移脚本输出名逐项追踪）；新功能本身验证正常（7/7 CTest、16/16 集成、50 Python、21 model-export、`qc_env_test` 通过），以下均为遗留问题。

- **CONFIRMED**：已实测/机械验证。
- **PLAUSIBLE**：触发条件依赖未来输入或当前不存在的数据，逻辑已核实但未复现。

---

## 正确性

### 1. `inference/scripts/qc_env.sh:25` — 回退分支与本地分支对同一产物结论相反【CONFIRMED】

文件名回退（主机 GGUF 缺失时）把 `*-cfg-*-fsq_lm10.gguf|*-cfg-*-dit_fsq_*.gguf` 映射为 profile=off，但本地文件分支（qc_model.py）对 `voxcpm1.5-0.5b-cfg-qat-P-smoke-fsq_lm10.gguf`（实测为 P 布局、21 个 DiT Q8_0）返回 dit-only。

**失败场景**：主机缺该 GGUF 时（models/ 常被清理或仅存板端），`MODEL=voxcpm1.5-0.5b-cfg-qat-P-smoke-fsq_lm10.gguf DIT_QC=cpu_q4 DIT_QC_SCOPE=mlp bash inference/scripts/guard_l4.sh` 被实测拒绝（"模型 … 不支持 DIT_QC=cpu_q4"，exit 1），文档规定的 P-smoke 配方无法复验；不显式传开关时静默按三开关全关运行，RTF/L4 记录对应与已验收基线（cpu_q4, q8_copy=21）不同的数值路径，且 `check_dit_shadow` 因 DIT_QC=off 直接 return 0 不做校验。`qc_env_test.sh:31` 还把 fsq_lm10→off 断言为正确行为，修复时须一并改测试。

### 2. `model-export/tools/export_gguf.py:472` — official 模式缺 `--output` 守卫，可静默覆盖在役 FP16 GGUF【CONFIRMED】

"实验权重须用 --output" 守卫被 `distill` 门控：detect_use_distill 仅按 `dit.cfg_mlp.linear_1.weight` 是否存在判定，不含 cfg_mlp 的实验目录在 official 模式下无任何保护，`--output` 省略时默认写入在役 `models/voxcpm1.5-0.5b-official-fp16.gguf`。

**失败场景**：`export_weights --official --output /tmp/exp/unified.safetensors`（或官方检查点更新后的重导出）后运行 `python -m tools.export_gguf --weights-dir /tmp/exp`：静默覆盖在役官方 FP16 GGUF，test_artifact_contract 的官方对拍基线与既有 L2/L4 记录随之指向不同权重；而 distill 分支的同场景会被 `source != cfg_source` 检查拦下——同一保障在两个模式不对称。

### 3. `inference/scripts/qc_env.sh:25` — 回退 glob 顺序截获默认策略 q4_0 名【PLAUSIBLE】

`voxcpm1.5-*-cfg-*-dit_fsq_*.gguf`（→off）排在 `voxcpm1.5-*-cfg-*-q4_0.gguf`（→distill-21）之前，case glob 的尾随 `*` 会吞掉 `lm10-q4_0`。

**失败场景**：未来出现按默认策略量化的 `<base>-dit_fsq_lm10-q4_0.gguf`（非 `-f16-q4_0` 拼接）并在无本地 GGUF 的环境运行：按 P 布局应得 distill-21（cpu_q4/q8_copy=21），实际落入 off 行拿到三开关全关且无任何报错——影子配置错跑直接作废该轮 L4/RTF。

### 4. `inference/scripts/qc_env.sh:27` — 迁移后的 `official-<exp>` 命名无法识别【CONFIRMED】

官方回退模式只识别 `voxcpm1.5-*-official-q4_0.gguf`，但 scripts/migrate_model_paths.sh 会把旧官方实验产物 `voxcpm1.5-0.5b-unified-<exp>-f16-q4_0.gguf` 改名为 `voxcpm1.5-0.5b-official-<exp>.gguf`，这些迁移产物不匹配任何回退模式。

**失败场景**：实测 `MODEL=voxcpm1.5-0.5b-official-dit_fsq_lm10.gguf`（以及 `-dit_fsq_mat19.gguf`）走回退分支时命中 `*)` 报 "无法识别模型，请提供同源 GGUF" 并 exit 1；改名前旧名 `voxcpm1.5-0.5b-unified-dit_fsq_lm10-f16-q4_0.gguf` 曾被第一模式 `*-f16-q4_0.gguf` 正确判为 off。迁移脚本自己产出的名字让 qc_env 从可用变为硬失败（run_qa.sh 的 case 却能处理同一名字，两侧不一致）。

### 5. `model-export/tools/export_gguf.py:476` — `general.name` 改为 stem 派生，归档哈希漂移【CONFIRMED】

默认 model_name 从固定串（"VoxCPM1.5-0.5B-Distill-Unified-fp16" 等）改为 `output_path.stem`，改变 GGUF `general.name` KV；quantize.cpp 用 `gguf_set_kv` 整体复制 KV，因此重新导出→量化的字节流与文档归档哈希不再一致。

**失败场景**：对同一 P-smoke 检查点重跑 export_gguf→quantize（docs/quantization-qa.md §6.7 的候选生成流程）得到的 GGUF 与 docs/performance-and-acceptance.md 记录的 `f16c163ac…`（R0 数值对照基线）哈希不同，逐字节对照（R0 复核）静默失效；逃生门 `--model-name` 未在文档任何位置说明。

### 6. `quantization/run_qa.sh:31` — 旧名兼容链接推导出不存在的 fp16 基准【CONFIRMED】

FP16 基准推导 `${PRODUCT%-*}-fp16.gguf` 对仓库刻意保留的旧名兼容链接推出不存在的 `…-f16-fp16.gguf`；qc_env.sh 的 case 处理了 `-f16-q4_0` 旧后缀，run_qa.sh 未镜像。

**失败场景**：在已迁移工作区按文档"显式传入旧文件名"运行 `bash quantization/run_qa.sh models/voxcpm1.5-0.5b-distill-unified-dit_fsq_lm10-f16-q4_0.gguf`：case 命中 `*-q4_0.gguf` 分支，推导出 `…-dit_fsq_lm10-f16-fp16.gguf`（不存在），run_qa 在第 47 行报 "fp16 基准不存在" exit 1，而正确同源基线 `voxcpm1.5-0.5b-distill-unified-fp16.gguf` 就在旁边（兼容链接）。

### 7. `scripts/migrate_model_paths.sh:36` — `assets/mock/dit_distill.npz` 兼容链接规则缺失【CONFIRMED】

docs/model-variants.md「从旧目录迁移」表声明 `assets/mock/dit_distill.npz` → "指向 CFG 默认参考的兼容链接"，但脚本没有任何对应规则（npz 迁移只覆盖 `assets/qat/*/dit_distill.npz`），兼容链接目前只靠 git 的 typechange 提供。

**失败场景**：旧工作区中该文件是本地改过的普通 npz（如本地重录的旧帧数参考）时，运行文档要求的迁移脚本后该文件原样保留且无链接；此后 `record_distill_dit --out assets/mock/dit_distill.npz` 因 resolve() 不等于 REFERENCE 而绕过实验守卫，把新参考写成旧路径的第二个普通文件，两份开环参考互相漂移，按旧路径回放的工具比对到过期帧。

### 8. `scripts/migrate_model_paths.sh:52` — info.json 保留旧后缀，破坏配对约定【PLAUSIBLE】

`${new/-f16-q4_0.gguf/.gguf}` 的去后缀锚定在 `.gguf` 扩展名上，而第 48 行的 glob 同时匹配 `*.json`：同名 `-f16-q4_0_info.json` 兄弟文件只做前缀替换、保留旧后缀，与改名后的 GGUF 不再成对。

**失败场景**：遗留 `voxcpm1.5-0.5b-distill-unified-dit_fsq_lm10-f16-q4_0_info.json` 迁移后变成 `…-cfg-k12_single_v1-dit_fsq_lm10-f16-q4_0_info.json`，而其 GGUF 变为 `…-dit_fsq_lm10.gguf`，违反 `write_gguf_info_json` 的 `<stem>_info.json` 配对约定（当前 models/ 尚无此文件，属潜在问题）。

---

## 重复实现 / 简化

### 9. `quantization/validate_prefill_q4_0.py:90` — keep-f16「单投影」文法 4～5 处独立实现【CONFIRMED】

quant_policy.cpp:101-119 的解析器、本文件 `single` 表（90-97 行）与 `g.count("-") == 1` 整层启发式（115 行）、tests/cpp/test_keep_f16.cpp:113-117 与 tests/python/test_keep_f16_validation.py 的投影清单。

**风险**：新增投影或组形式须同步改 4 处，漏改任何一处即漂移；`count("-")==1` 按连字符数猜组型，未来任何含不同连字符数的合法组会被静默算错期望直方图，L1 门槛拿着错误的期望值做验收（与 D9"禁止按结果倒调门槛"冲突）。

**建议**：本模块内提取 `group_matrices(group) -> set[str]` 供两函数共用；跨语言由 quantize.cpp 同时写出解析后的张量名供消费。

### 10. `model-export/tools/export_weights.py:89` — 实验写入守卫三处实现【CONFIRMED】

"实验来源不得写默认产物"守卫以三种不同谓词和报错通道实现三遍：export_weights ValueError、export_gguf ValueError（且多一个 `distill and` 门控，见第 2 项）、record_distill_dit parser.error。

**风险**：三个实现的触发条件、错误通道和退出码互不一致（traceback 的 ValueError vs argparse exit 2）；修一个 bug 只改一处，其余工具仍会把实验检查点写进在役 `weights/cfg/k12_single_v1/unified.safetensors` 或覆盖在役 dit.npz。

**建议**：收敛为 tools/common.py 的单个 helper（三个工具均已 import common），或放进公共写路径。

### 11. `scripts/migrate_model_paths.sh:48` — 产物名映射三份实现，已实际漂移【CONFIRMED】

同一份旧→新产物名映射存在三份：本脚本的 bash 字符串重写（48-52 行）、docs/model-variants.md 的散文表、inference/scripts/qc_env.sh 内嵌的名称 glob——本轮 diff 中后两者已实际漂移（fsq_lm10/off 档、`official-<exp>` 未识别）。

**风险**：下次换检查点或新增实验名时 bash、文档、glob 三处必有一处漏改且无测试报警，产物要么报"无法识别模型"要么被误归 distill-21 影子档（按项目规则该配置音频与 RTF 作废）。

**建议**：映射落成一份机器可读文件（仿 config/dit_layouts.json 先例），脚本消费它并生成/校验文档表与 qc_env 模式。

### 12. `model-export/tools/export_gguf.py:466` — 默认产物文件名字面量散布 ~25 文件【CONFIRMED】

默认产物文件名（`voxcpm1.5-0.5b-{official,cfg-k12_single_v1,cfg-qat-<exp>}*`）以字面量出现在约 25 个文件 35+ 处（7 个 shell 入口、2 处 C++ 默认值、8 个 validate_*.py 默认、测试与 fixtures），而 model-export/tools/common.py 已是共享常量模块。

**风险**：下次换学生检查点要重复整轮 ~30 文件手工扫描；最危险的漏改是校验器 `--fp16` 默认仍指旧基准，候选与错误基线逐张量对照产出错误验收记录。

**建议**：common.py 导出 `DEFAULT_GGUF_*`/`gguf_name(variant, quant)`；shell 侧用一个被各入口 source 的 `scripts/lib/model-defaults.sh`。

### 13. `.gitignore:79` — `/dit-qat` 软链 + ignore 兼容补丁可删除【CONFIRMED】

新增忽略 `/dit-qat` 只是为藏住 migrate_model_paths.sh 创建的本机兼容软链，而仓库代码已无任何 `dit-qat/` 引用（唯一引用是迁移脚本自身）——改名已完成，软链+ignore 属于可删除的兼容补丁。

**风险**：该规则永久遮蔽整类路径：旧克隆里若重新出现真实 `dit-qat/` 目录，git status 与 lint 永远看不见其中积累的未跟踪内容；全新克隆根本没有软链，兼容承诺落空。

**建议**：删除建链逻辑与这条 ignore，只保留 `dit-qat-distill/` 单一真实目录（同步修订 docs/model-variants.md 的链接措辞）。
