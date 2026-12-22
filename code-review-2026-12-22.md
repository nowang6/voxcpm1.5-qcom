# 代码审查发现（2026-12-22）

审查范围：`git diff @{upstream}...HEAD`（3 个本地提交，含 dit-qat→dit-qat-distill 改名、Q8 实验脚本、config/model-defaults.env 与 keep-f16 分组机制）+ `git diff HEAD`（22 个文件）+ 5 个未跟踪新文件，共 130 个文件的合并 diff。

共 15 条发现，按严重度排序：12 条 CONFIRMED（3 条已在主机实测复现），3 条 PLAUSIBLE。

数值正确性项已核验为正确、未列入发现：A12（`5e8c791c…`）/fp16（`be7eaff4…`）/mat19（`9ae80f0c…`）三个 SHA-256 与本机 `models/` 实测一致，`ordered_gptq` 逆置换、`compensate` 的 GPTQ/CD 数学、`quant_policy` 的 `from_chars` 与重叠校验、`model_profile`/`fp16_baseline` 对新名字的判定。

---

## 1. P0 板端 rsync 清单漏同步 model-defaults.env（CONFIRMED，已复现）

- **文件**：`inference/README.md:315`
- **类别**：correctness
- **问题**：P0 板端 rsync 清单没有同步 `config/model-defaults.env`，而本次改动让 `profile.sh` 新增了对它的硬依赖（第 4 行 `source ../../config/model-defaults.env`），按 README 手工部署后 `board.sh` 启动即失败。
- **失败场景**：按 inference/README「P0 内核验证」代码块 rsync `inference/scripts/{p0_qcs8550.sh,board.sh,profile.sh,lib,rtf.awk,p0_split.awk}` 到 `qu:$remote/` 后执行 `bash scripts/p0_qcs8550.sh A4 B4 AB`：板端 `$remote/inference/scripts/../../config/model-defaults.env` 不存在，`profile.sh` 在 `set -euo pipefail` 下 source 失败退出，`board.sh` 的 trap 写入 `../results/status=FAILED`，整个 P0 运行在任何测试前判 FAILED（自动化路径 `inference/scripts/lib/host.sh:66` 已同步该文件，仅此文档流程损坏）。

## 2. 文档目录名改回 dit-qat，与已提交改名矛盾（CONFIRMED）

- **文件**：`dit-qat-distill/docs/training-P-lr1e-6-degradation.md:178`
- **类别**：docs
- **问题**：本次未提交的文档改动把目录名改回 dit-qat（本文件 178/191/218/584/596 行、`qat-w8a8-plan.md:97`、新文件 `training-P-full-lr1e-7.md:282`），与已提交的目录改名 dit-qat→dit-qat-distill 自相矛盾。
- **失败场景**：按文档复现帧 13 / 退化分析：`cd dit-qat && source .venv/bin/activate` 在本机和新克隆都报 No such file or directory（仓库里只有 `dit-qat-distill/`，AGENTS.md、`scripts/test_model_paths.sh:32`、`scripts/migrate_model_paths.sh` 均以 dit-qat-distill 为准）；同一批改动还把 `--gguf` 指回迁移别名 `../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf`（新克隆不存在），复现流程无法执行。

## 3. e2e 默认步骤硬编码 cuda 与绝对路径，无回退（CONFIRMED）

- **文件**：`scripts/e2e.sh:68`
- **类别**：correctness
- **问题**：默认 `DISTILL=1` 的第 2 步从纯 CPU 的 quantize 改为调用 `quantization/build_gptq149_a12.py`，该脚本硬编码 `device="cuda"`、绝对路径校准清单与 AudioVAE，并钉死输入 FP16 与输出的 SHA-256，且无 `--device`/跳过/回退入口。
- **失败场景**：在无 GPU 或缺 `/data/datasets/cfg-distill/voxcpm1.5/k12-manifest/manifests/train.jsonl` 的主机上 `bash scripts/e2e.sh`：第 1 步导出完成后第 2 步抛 RuntimeError/FileNotFoundError，流水线中止且 `models/` 不更新；导出或工具链（torch/ggml）任意字节漂移则触发「实验权重不匹配」/「产物与已验收 A12 不一致」，除手工设 `Q4_MODEL=$CFG_Q4`（项目记录 L1/L2/L4 均不过）外没有回退，一条龙入口也不再能产出新部署候选。

## 4. common.py 解析 env 遇注释或空行即崩溃（CONFIRMED，已复现）

- **文件**：`model-export/tools/common.py:21`
- **类别**：correctness
- **问题**：用 `dict(line.split("=",1) for line in model-defaults.env.splitlines())` 解析配置，遇任何注释或空行即抛 ValueError；该模式在本次 diff 新增于三处（`common.py`、`quantization/tests/fixtures/gen_voxcpm15_manifest.py:27`、`dit-qat-distill/tests/test_fakequant.py:25`），而 7+ 个 shell 消费者都用 source，可容忍注释。
- **失败场景**：在 `config/model-defaults.env` 加一行注释或空行（shell/CMake 消费者都允许）后，`import tools.common` 立即抛 "dictionary update sequence element #0 has length 1; 2 is required"，export_weights/export_gguf/verify_distill/record_distill_dit 以及 run_qa.sh 的 L0/L1 全部在参数解析前崩掉；该写法也不去空白（`CFG_FP16 = x` 会产生带空格的键）。

## 5. configure_qc 泄漏 DIT_QC 到调用者 shell（CONFIRMED，已复现）

- **文件**：`inference/scripts/qc_env.sh:83`
- **类别**：correctness
- **问题**：`configure_qc` 把 DIT_QC/PREFILL_QC/LM_QC/DIT_Q8_COPY_EXPECT 写进调用者 shell（未 local），同一 shell 里换 MODEL 重新 source 会读到上一次泄漏的 DIT_QC，触发误导性的 profile 策略报错（泄漏在改动前已存在，本次把默认模型切到 CFG_DEPLOY 使其更易触发）。
- **失败场景**：先 `MODEL=$CFG_Q4; source scripts/qc_env.sh`（DIT_QC=cpu_q4 等），再 `MODEL=$CFG_DEPLOY; source scripts/qc_env.sh`：第 59 行 `value=${!key:-${!full:-}}` 取到泄漏的 cpu_q4，profile=off 的策略检查报「模型 ...-dit_fsq_mat19_gptq149_a12.gguf 不支持 DIT_QC=cpu_q4」并 return 1，调用脚本被中止；仓内测试只因 `qc_fixture.sh` 预先 unset 全部键且每个 source 都在子 shell 里才通过。

## 6. CMake 默认模型仍指 q4_0，与脚本默认分叉（CONFIRMED）

- **文件**：`inference/CMakeLists.txt:137`
- **类别**：correctness
- **问题**：二进制默认模型仍由 CFG_Q4 生成（`VOXCPM_DEFAULT_MODEL=../models/...-q4_0.gguf`），而本次改动把所有脚本默认 MODEL 切到 CFG_DEPLOY（A12，三影子全关），两套默认分叉。
- **失败场景**：在 `models/` 同时存在两份文件的工作区里，从 `inference/` 直接运行 `build-host/examples/tts-bin`（不传 `--model`）会静默加载 `voxcpm1.5-0.5b-cfg-k12_single_v1-q4_0.gguf` 并产出音频/RTF——这正是 AGENTS.md 与 inference/README 记录为 L1、主机 L2、默认配置 L4 均不过、按规则其音频与 RTF 无效的候选，加载时无任何提示。

## 7. 逆置换表达式依赖传入形状，平铺时静默错序（PLAUSIBLE）

- **文件**：`quantization/q8_gptq_refine.py:23`
- **类别**：robustness
- **问题**：`encoded[:, order.argsort()]` 能正确逆置换块序，只是因为传入 compensate 的 raw 是 3-D 块视图、其 `packed.reshape_as(raw)` 恰好也返回 3-D；同一表达式作用在平铺 raw 上（encode 的非有序路径就是平铺的）会按「列」而非「块」索引。
- **失败场景**：后续把 compensate 改成返回平铺字节、或把这行复制到其他平铺调用处时，不会报错而是静默写出字节错乱的 GGUF；更稳的一行写法是 `encoded.reshape(rows, -1, 34)[:, order.argsort()].reshape_as(raw)`，把「按块逆置换」写显式，不依赖被调方的返回形状。

## 8. mat19_inputs 校验后丢弃，文件名三处手工重复（CONFIRMED）

- **文件**：`quantization/build_gptq149_a12.py:49`
- **类别**：maintainability
- **问题**：`scale.mat19_inputs(prefix)` 只为校验被调用、返回值被丢弃，source/baseline 两个路径又在第 29、31 行用同一 f-string 手工拼了一遍（mat19_inputs 内部还有第三份），三处独立拼写同一对文件名。
- **失败场景**：改了其中一处（prefix 拼法或文件名）后，SHA-256 钉住的可能不再是 `refine.encode(baseline, source, ...)` 实际读写的文件，A12 字节一致性这道验收闸门就此失效；改为 `baseline, fp16 = scale.mat19_inputs(prefix)` 并删除手工构造即可消除。

## 9. AGENTS.md 仍写默认部署 dit_fsq_lm10（CONFIRMED）

- **文件**：`AGENTS.md:5`
- **类别**：docs
- **问题**：主管护文档 AGENTS.md 未随本次改动更新：仍写「常规部署示例使用 dit_fsq_lm10」（第 5 行）与「常规部署仍用 dit_fsq_lm10」（第 9 行），而 diff 已把默认部署切到 GPTQ149-A12 且脚本默认三影子全关；`docs/quantization-qa.md:11` 的「部署示例另用 dit_fsq_lm10」同样未改。
- **失败场景**：后续按 AGENTS.md 的「当前状态」或「合成、对拍与 RTF」章节工作的人/agent 会用 q4_0+在役影子（cpu_q4/cpu_q8/cpu_q4）测 RTF 与 L4，而脚本实际默认部署的是三影子全关的 A12，L4 判定与 mu cos/RTF 数字会被归到错误候选上，违反 AGENTS.md 自身「影子开关的数值以 L4 为准，未通过的配置音频和 RTF 均无效」的约束。

## 10. os.replace 替换符号链接本身，破坏链接写入（CONFIRMED）

- **文件**：`model-export/tools/record_distill_dit.py:240`
- **类别**：correctness
- **问题**：写参考用 `path.replace(args.out)`（os.replace），它替换目标路径上的符号链接本身而不是穿过链接写入，与 guard_output 注释「通过兼容链接写入时保留链接」矛盾。
- **失败场景**：`ln -s /share/refs/current.npz out.npz && python -m tools.record_distill_dit --out out.npz`：guard_output 对非冲突路径原样返回，随后 os.replace 把 out.npz 变成普通文件——链接被破坏，`/share/refs/current.npz` 的其他消费者继续读到旧参考；仓内别名 `assets/mock/dit_distill.npz` 之所以安全，只是因为 guard_output 把它重定向到 REFERENCE。

## 11. PREFIX 耦合在役 CFG_FP16 名字，改名即失配（CONFIRMED）

- **文件**：`quantization/q8_scale_experiment.py:14`
- **类别**：maintainability
- **问题**：`PREFIX = Path(str(qa.DEFAULT_GGUF_CFG).removesuffix("-fp16.gguf"))` 把四份实验脚本（scale/rounding/awq/gptq_refine）与 `config/model-defaults.env` 里可变的在役 CFG_FP16 名字耦合，而本次 diff 正是在改这些名字。
- **失败场景**：下次更新 CFG_FP16（本次就从 distill-unified 换成 cfg-k12_single_v1）后，四份实验要么在 mat19_inputs 报「实验权重不匹配」，要么若只更新了其中硬编码的两个 SHA 就在与结果文档（q8-scale/rounding/awq/gptq-refine-results.md）不同的模型上重跑校准，文档数值不再可比。

## 12. 产物已钉摘要仍每次全量重算 GPU 流水线（CONFIRMED）

- **文件**：`quantization/build_gptq149_a12.py:57`
- **类别**：efficiency
- **问题**：产物已钉死为 A12_SHA256，但脚本每次运行都从零重算整条 GPU 流水线（AudioVAE 特征提取 + 64 次 prefill + 149 个 GPTQ 编码 + 约 2 GB 文件读写），从不检查 `models/$CFG_DEPLOY` 是否已与该摘要一致。
- **失败场景**：首次之后每次默认 `bash scripts/e2e.sh` 都重新推导字节完全相同的文件（本机 models/ 已有摘要匹配的 A12），浪费数分钟 GPU 时间与约 2 GB I/O；且设备硬编码 "cuda"，迫使每台跑默认 e2e 的主机都配 GPU，尽管已验收产物本可先读一次摘要命中后直接硬链接到 `$stage`。

## 13. AWQ 校准 hook 全量驻留激活，显存峰值高（PLAUSIBLE）

- **文件**：`quantization/q8_awq_experiment.py:61`
- **类别**：efficiency
- **问题**：calibrate 的 forward-pre-hook 把每条录音、每个 norm 键的完整激活 `[positions,1024]` 追加进 inputs 并在整个校准循环期间全量驻留，而 search() 只用 `x.abs().mean(0)` 和 `x[::8]`。
- **失败场景**：约 48 个键 × 64 条录音的完整激活同时驻留显存，`torch.cat(inputs.pop(key))` 又复制一份，在 8～12 GB 显卡上与模型/KV 并发时可能 OOM 或触发分配器重试；在 hook 里累加 `x.abs().sum(0)` 并只保留 `x[::8]` 可降一个量级且数学等价（`q8_rounding_experiment.collect_gram` 已是只留 n×n 的写法）。

## 14. mat19 前置校验四脚本逐字复制且文案漂移（CONFIRMED）

- **文件**：`quantization/q8_gptq_refine.py:77`
- **类别**：maintainability
- **问题**：「checked_f16_groups + 枚举 base_lm Q8_0 并断言 149 个」的 mat19 前置校验在 4 个脚本里逐字复制（`q8_scale_experiment.py:206`、`q8_rounding_experiment.py:145`、本文件 76-79、`build_gptq149_a12.py:52-56`），报错文案已漂移（「需要 mat19 布局」vs「需要 mat19 的 149 个 Q8_0 投影」）。
- **失败场景**：布局换成 mat53/mat77 等新实验时要在 4～5 处同步改同一个判断，漏改一处该脚本就对错误布局继续跑 GPTQ；文案不一致说明已开始漂移，应在 q8_scale_experiment 提供 `mat19_q8_names(reader)`（或让 `mat19_inputs()` 顺带返回 names 并内部断言）。

## 15. 用文件名比较选构建器，策略叠在配置名上（CONFIRMED）

- **文件**：`scripts/e2e.sh:66`
- **类别**：maintainability
- **问题**：用 `[[ $Q4_MODEL == "$CFG_DEPLOY" ]]` 的字符串比较决定走 GPTQ 构建器还是基础量化器，是把构建方式这一策略特例叠在共享配置的文件名上。
- **失败场景**：在 model-defaults.env 改 CFG_DEPLOY 名字、或复制该脚本给新布局（如 A11/A12 以外的变体）时，走不走 GPTQ 完全随文件名静默切换，无法为同一文件名显式选择构建器；在 `config/model-defaults.env` 增加 `CFG_DEPLOY_BUILDER` 字段（脚本读它）可把「哪个模型用什么构建器」收敛到同一份配置，也消除第 67 行的 DISTILL 复查特例。

---

审查方法：10 个查找角度中 6 个由子代理完成（其中 Angle C 实际跑通了 scripts/test_model_paths.sh、inference 的 qc_env/profiles/qc_model 测试、quantization 的 Python+集成测试、model-export 的 pytest，全部通过），4 个角度因 API 限流由主上下文补齐。全部发现经逐条核验（Phase 2）后收录。
