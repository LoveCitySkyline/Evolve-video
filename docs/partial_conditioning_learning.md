# 部分证据学习：partial-conditioning-evidence-v1

本次修改是训练协议更新，验证协议仍是 `grounded-reassessment-v41.4`。
不调整质量标准、KS/净收益权重、准入条件或总生成预算。

## 原来的问题与新的行为

旧 factorial/single 训练遇到某一个 seed 的任一必要指标未知，就提前结束整轮。
这既丢失了其他完整比较，也阻止后续候选完成配对。

新协议在 `unresolved_policy=continue` 下保留部分基线，在候选阶段也兼容
`candidate_review_policy=skip-experiment` 的旧配置；后者现在不会因一个未知
候选丢弃其他候选。显式 `stop` 仍然停止。legacy 训练、验证准入和最终测试
的完整证据要求不变。

- 按原计划继续收集所有 seed 和候选，仍受原来的硬预算约束。
- `anchor → A` 完整时可以正常写入策略记忆，即使 B 不完整。
- 必须四臂、全部 seed 完整，才向原有经验图写入完整质量的 factorial 交互。
- 部分比较独立保存质量区间、每个指标的配对信息、冷启动路径成本。
  某个指标在全部计划 seed 上完整时，保留该指标的点估计；其他指标仍未知。
- 后续相同任务族的训练提案会收到压缩后的部分经验，包含策略、完整指标
  收益、区间和成本，用于探索。它不是已准入策略，不进入测试期的策略记忆。
- 父路径质量不完整时，候选探索使用已有经验/成本启发式，明确记录
  `unresolved_parent`，不捏造 KS 父路径分数；硬预算和部署成本比例限制仍生效。
- 原有完整证据、必需指标保护、质量退化保护仍决定路径选择与验证准入。
  未知轮次不推进“已测得没有改善”的耐心停止计数。

## 未知、成本和区间

未知分数是 `null`。对归一化质量，只知道其可能位于 `[0,1]`。
例如三个 seed 的质量收益为 `0.2, 0.2, unknown`，第三个 seed 的基线质量
为 `0.5`，则整组平均收益区间为 `[-0.0333, 0.3]`，均值字段仍为 `null`。
不会把未知赋成 0，也不会只平均前两个 seed。

收益区间是基于缺失信息的可能范围，**不是置信区间**，不解决 VLM 本身的
视觉误判。原始指标和聚合轴同时保存供诊断，不把它们重复相加成新奖励。

成本单独核算：

- `generation_cost`：完整路径冷启动调用数、生成秒数，不因缓存命中变成免费。
- `reserved_budget_delta` / 总账：本次实际预留的新增生成开销，保持原有记账规则。
- 未执行的 seed/臂不会获得成本零值；已知成本对可以保留，但总体成本均值
  在计划配对不全时仍为 `null`。
- 净收益区间使用既有成本权重；没有完整质量就不产生完整净收益点估计。

## 缓存、恢复与输出

未知评估仍保存到 `unobserved_evaluations/`；重读同一评估时检查媒体哈希，
直接复用其未知结论，不重新生成、不为相同未知追加验证调用。
新增继续执行的候选会正常消费原预算，并不承诺比旧的提前退出花得更少。

每个 seed 完成后都会写入部分学习快照，预算耗尽或中断不会抹掉此前信息：

- `partial_learning/0000.json`：计划 seed 分母、完整/部分单元、指标配对、成本与交互区间。
- `interactions/0000.json`：完整比较仍在 `comparisons_to_parent`；部分比较在
  `partial_learning`，状态为 `partial_evidence`。
- `checkpoint.json` 的 `partial_learning`：供后续训练提案使用的经验快照。
- `quality_cost_report.html`：显示部分比较的覆盖率、收益区间和成本。

### 已结束的 V41.4 实验：先离线恢复，不生成

同步 `src/evovideo_skill/`、`scripts/`，建议也同步 `tests/` 和本说明。
在服务器仓库根目录执行：

```bash
PYTHONPATH=src python scripts/recover_partial_conditioning.py \
  --run-dir outputs/h3_v414_pilot_EJLHlH \
  --output outputs/h3_v414_pilot_EJLHlH.partial-learning.json
```

这个命令没有模型调用，不生成视频，不更改旧分数、checkpoint、frozen
strategies 或原始总账。输出文件必须不存在，防止覆盖先前分析。
它利用旧实验已经落盘的评估恢复部分配对；旧流程尚未执行的臂/seed 保留缺失。
离线恢复报告不会自动成为已准入策略，也不会伪装成重新完成的实验。

### 新实验

保留已有 pilot 配置和 `unresolved_policy=continue`，使用新的输出目录。
训练协议指纹已改变，不能在旧实验目录用 `--continue` 混跑新旧协议。
新协议内部恢复仍用相同配置、相同协议和 `--continue`，复用已完成评估。
不要为了补这个离线报告而重跑旧实验。

## 验证范围

测试覆盖：一个未知保留其他完整臂、基线部分未知继续探索、固定 seed 分母、
负收益与成本节省、未知字段屏蔽、跨测量协议拒绝、恢复不重复调用、测试数据
不流入训练、旧结果离线恢复且不修改源文件。完整证据路径与原配对效应保持一致。
本地测试不代表服务器真实视频的视觉判断准确率，也不保证策略一定产生收益。

本次验证：全量回归 1,114 项通过，随后将额外通过的“主动搜索 + KS + 部分基线”
集成场景加入回归测试。未调用真实 H3 或验证模型 API。

## 分指标经验驱动搜索（dimension-conditioned-learning-v1）

部分证据不再只存在于报告中。新的 `exploration_strategy_memory.json` 保存每条
条件策略的分指标收益、退化、固定 seed 分母、收益界限和冷启动生成成本。
`signed_interaction_graph.json` 的节点和边也保存 `bounded_observations`：节点是
单项修改效果，边是同一 factorial 内的组合交互；直接观测的 joint 效果单独保留。
重复恢复同一轮会更新同一条记录，不会增加独立任务支持数。

搜索先匹配条件修改前后的图结构与任务上下文。已有直接 joint 经验时优先使用；
否则组合两个因子与交互的上下界。未测量的因子/指标保留区间，不填零。
跨任务结构迁移仍需原有最小独立任务支持数。不同测量覆盖率或失败指标列表不会
使同一结构经验失效，但任务模式、参考条件和图结构仍须匹配。

候选排序使用配置的指标，或固定质量轴（不同时给轴及其子指标投票），按现有
`exploration_beta` 在区间内构造调度指数，并扣除最严重的已证实指标退化。
再使用原有成本权重扣除候选真实图结构的冷启动成本与实验成本。这个指数只用于
决定先实验哪条路径，不是观测奖励、统计置信界或最佳博弈解。逐指标负经验还会
进入训练 planner 的 `dimension_strategy_memory`，提示避开已知有害修改。

正式 `StrategyMemory`、完整配对收益、保护检查、KS 最终选择、验证准入和冻结测试
保持原规则。探索经验条目可以非零，而已准入条目仍为零；两者必须分别报告。
训练以外的反馈不会更新探索经验。总预算、成本权重、任务阈值不自适应改变。

### 复用 GKXQN1 并继续同一总预算

同步目录：`src/evovideo_skill/`、`scripts/`、`tests/`；文档可同步 `docs/`。
不需要覆盖服务器 `outputs/`、重新准备素材或重新生成已有视频。
保留原输出目录，因为新缓存会引用原媒体文件。

```bash
PYTHONPATH=src:tests python -m unittest \
  test_conditioning_dimension_learning test_conditioning_partial \
  test_conditioning_graph_search test_conditioning_interactions

old_run=outputs/h3_partial_learning_pilot_GKXQN1
run_dir="$(mktemp -d outputs/h3_dimension_learning_XXXXXX)"

PYTHONPATH=src python scripts/prepare_dimension_learning.py \
  --run-dir "$old_run" \
  --config outputs/h3_v414_pilot_EJLHlH.config.json \
  --output-dir "$run_dir" \
  --max-searches 7
```

这是离线重建：模型调用和生成调用为零。要求源训练已经结束。校验原协议、完整
任务划分、素材哈希、图结构和评估身份；只允许增加 `max_searches`。自动继承
原有效配置（含命令行覆盖）、已完成迭代、完整/部分训练评估、节点缓存和预算。
已使用 54 次调用/324 秒会继续占用 240 次/1440 秒上限；自动复核的调用预算也继承。
7 是累计轮数：已有 2 轮，再最多做 5 轮。若训练轮数上限或预算先用完，则更早停止。
沿用已有 family-balanced 顺序，smoke15 的后续 5 轮包含其余训练任务和前两个任务的第二轮。

检查输出的 `exploration_strategy_count`、`inherited_budget`、`next_iteration`。
`learning_import.json` 记录源文件哈希和继承情况，原评分和原目录不会改写。
新目录中的 `continuation_config.json` 是续跑配置。环境变量必须与原实验保持一致；
若模型、端点、任务或其他运行协议改变，启动会拒绝续跑，不能混合当作同协议结果。
导入现在将旧代码指纹与目标代码指纹分别写入 `learning_import.json.code_migration`，
新协议绑定导入时的当前代码，旧评分仍保留原协议与来源。原实验实际生效的 runtime
配置也会带入续跑配置。只有经过显式导入的训练节点缓存才允许跨该代码指纹复用，
模型、工具、输入、生成提示词协议与媒体哈希仍需匹配。

```bash
set -o pipefail
export CONDITION_RUNTIME_VERIFIER_MODEL=qwen3.8-flash
export CONDITION_FINAL_VERIFIER_MODEL=qwen3.8-flash
unset H3_MAX_API_CALLS VIDEO_OUTPUT_DIR AGENT_STATE_DIR H3_RESOLUTION

bash scripts/run_h3_conditioning_graph_search.sh \
  --config "$run_dir/continuation_config.json" \
  --output-dir "$run_dir" --phase learn --continue --restore-import-model \
  2>&1 | tee "${run_dir}.log"
```

这里必须使用 `--continue`，因为离线导入已经创建 checkpoint。源观测会经过哈希
检查后复用；源视频变动或丢失时明确报错，不静默重新生成。可在启动前加 `--dry-run`
检查配置，但 dry-run 不代替启动时的完整协议匹配校验。
`--restore-import-model` 从已校验的导入协议恢复 `CODEX_TOOL_MODEL`，不修改沙箱或
权限设置；仅适用于使用 Codex planner 的导入。其他环境覆盖仍需和原协议一致。
发生不一致时，`protocol_mismatch.json` 列出变更字段，不写出配置值或密钥。

若已经用旧导入脚本建立了目录，并在第一次启动时遇到代码指纹不一致，可原地修复：

```bash
run_dir=outputs/h3_dimension_learning_vyZFNc
set -o pipefail
PYTHONPATH=src python scripts/repair_dimension_learning_import.py --run-dir "$run_dir" &&
bash scripts/run_h3_conditioning_graph_search.sh \
  --config "$run_dir/continuation_config.json" \
  --output-dir "$run_dir" --phase learn --continue --restore-import-model \
  2>&1 | tee -a "${run_dir}.log"
```

修复程序离线重建导入预期状态，检查源文件、原观测、缓存、预算和训练进度。
只允许迁移代码指纹并补充旧训练缓存命名空间；已产生新训练进度、源文件改变或
评估/生成参数不一致时拒绝修改。原文件备份在 `import_repair_backup/`，迁移记录
在 `import_repair.json`。不会重新生成视频、重新打分或重置预算。

完成后查看 `learning_summary.json` 中的 `exploration_strategy_count` 与
`strategy_count`，以及 `signed_interaction_summary.json` 的 `dimension_evidence`。
`search_decisions/*.json` 中 `dimension_acquisition` 显示经验如何影响排序，
`acquisition_before_dimension_learning` 可对照原排序分数，`cost_tradeoff` 仍单独记录。
不要把调度指数当最终质量收益或成本最优性证明。

分指标学习版本验证：最终全量回归 1,127 项通过（123.446 秒），其中新增 12 项
覆盖分指标正负收益改变候选排序、组合交互、未知区间、独立任务计数、缓存去重、
源协议/预算/素材校验、旧评估与节点复用、以及导入后 planner 和搜索实际使用经验。
未调用真实 H3 或验证模型 API；服务器上的视觉准确性和策略收益仍须由实验报告确认。

导入续跑修复验证：全量 1,134 项通过（134.694 秒），分指标学习与续跑专项
19 项通过。新增覆盖生产 CLI 指纹生成、旧指纹拒绝、原目录修复后继续训练、
旧节点缓存跨显式导入复用、预算不重置、拒绝修改已推进的导入，以及仅恢复
Codex 模型而不修改权限设置。未执行服务器上的付费生成或评估。

### 验证服务临时 HTTP 故障或 TLS EOF 的有限恢复

若续跑在不同请求上偶发 HTTP 504，可使用独立脚本减少手动重启。本脚本不修改
`src/`、协议、模型配置、评分或预算；也不删除缓存。仅在当前进程明确以验证不可用
退出、且本次新追加的调用日志确认终止请求是 HTTP 429/500/502/503/504，或
`URLError` 中明确的 TLS EOF 提前断连时恢复。TLS EOF 必须同时匹配本次终端诊断
和新调用记录的 `provider_diagnostic`，包括请求 operation、模型和断连原因；
不会泛化重试所有 URL/SSL 错误，也不会关闭 TLS 验证。
权限/欠费、格式/证据问题、预算退出、协议变化、程序异常和 Ctrl-C 均不会自动重启。
证书验证、主机名、DNS 和其他未识别的传输错误也不自动重试。

已有 V41.4 实验只需同步 `scripts/resume_conditioning_transport.py`；可选同步
`tests/test_conditioning_transport_resume.py` 后执行下面的离线测试。不要为了这次
传输修复覆盖为 V41.5 的 `src/` 或修改旧实验的 `protocol.json`。

```bash
PYTHONPATH=src:tests python -m unittest test_conditioning_transport_resume
```

```bash
run_dir=outputs/h3_dimension_learning_vyZFNc
set -o pipefail
PYTHONPATH=src python scripts/resume_conditioning_transport.py \
  --run-dir "$run_dir" --max-resumes 2 --delay-seconds 60 \
  2>&1 | tee -a "${run_dir}.log"
```

默认使用当前目录的 `continuation_config.json`，固定执行 `--phase learn --continue`；
Codex 导入会恢复已记录的模型。最多启动三次（首次启动及两次恢复），等待依次为
60 秒、120 秒。次数上限是本次脚本调用的上限，不是整轮实验的全局次数上限。
额外的失败/重试请求可能产生验证费用，仍记录在 `calls.jsonl`；已消耗的生成预算
不会重置。恢复审计写入 `transport_resumes.jsonl`。服务持续异常时触顶停止，保留现场。
同一协议及媒体未变时，由原 runner 复用生成节点和已保存的评估分组。

该脚本的 11 项专项测试通过，包含真实子进程模拟临时 504/TLS EOF 后成功、重试次数与退避、
非传输故障不重启、旧日志不触发、配置变化停止及输入/checkpoint 不被脚本改写。
