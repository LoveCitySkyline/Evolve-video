# V41.7：单轮评估与证据依赖复用

评估协议：`scoped-evidence-reuse-v41.7`。复用协议：`dependency-scoped-measurements-v1`。
提示词仍为 V41.6 的 `scope-stable-prompts-v2`，属性观察协议、评分、质量维度及准入规则不变。

## 解决的问题

原来的整视频缓存以完整候选视频摘要区分结果。即使 repair_last 只改变最后一镜，
前两镜的同一证据也会重新送入 VLM；这会消耗调用，并给相同局部证据引入新的随机判断。
现在整视频缓存保留，另增加局部依赖组缓存。没有增加基础轮数、投票或纠正次数。

举例：同一任务中，候选 B 的第 0、1 镜与候选 A 完全一致，只改变第 2 镜。
第 0、1 镜可复用其局部判断；第 2 镜、全片指标重新评估。依赖前镜末态的指标还必须
匹配其授权上下文。若分镜时间、参考图片、身份约定或任务要求改变，即使部分像素相同
也不保证命中。

这是减少重复测量及其波动，不是证明已有视觉判断准确。第一次合法误判也可能被保留；
需要通过固定样本的独立校准衡量准确率，不能靠反复生成/评测到通过来纠正。

## 复用条件

| 层级 | 匹配内容 | 行为 |
|---|---|---|
| 整视频 | 原有视频/任务/协议/模型摘要 | 保留原有整视频缓存 |
| 局部基础评估 | 实际附带媒体的字节、顺序和标签；时间映射；参考条件；原任务；完整指标依赖组；评估配置和提示词指纹 | 整组复用第一份合法判断，包括负面和未知 |
| 局部增强复核 | 上述初评身份及初评快照；原始窗口的全帧内容、时间戳与颜色信息；引用素材；复核契约 | 复用已验证并提交的完整复核快照 |
| 全片及跨全片评估 | 继续使用完整候选视频 | 视频发生变化时重新判断，不拼接局部高分代替 |

- 只有 `repeats=1` 且启用缓存的局部组使用新缓存。显式配置独立重复评估时不会将轮次合并。
- 缓存位于同一个 verifier 根目录的 `scoped_measurements/initial/`、`scoped_measurements/review/`，
  runtime 与 final、不同运行互不混用。旧版结果不自动升级为新版观察。
- 原始视频来源摘要、媒体落盘位置等溯源字段不要求相同，但保留在审计记录里；
  时间、实际图片内容、引用集合及其他语义字段参与匹配。
- 高 FPS 复核不能只依赖基础低 FPS 的样本摘要。程序对原视频对应窗口的全部解码帧取摘要。
  有前镜依赖时保守匹配完整前窗口，因此可能少命中，但不会漏掉前镜变化。
- 全帧摘要仅用于确定媒体是否相同，不把原始全帧当成 VLM 已观察过的证据，也不提高已有分数。
- 网络失败、格式无效、未提交的复核、预算不足，不会成为可复用的质量判断。
  完整合法的未知可以复用；不从多个快照中挑正分拼接。
- 写入采用跨进程锁和原子文件替换；条目校验和不符时停止使用该缓存，不静默接受损坏分数。

## 预算、成本与审计

基础评估保持一轮，已有那一次格式纠正和有界增强复核上限保持不变。
复用在新复核预算预留之前完成。命中不再扣调用/时间预留，也不重置已有消耗。
已有合法快照的读取不受本轮新复核排队位置影响；即使组件本轮未获新调用名额，
同证据缓存命中仍读取已有结果，调度记录标注 `effective_action=reuse_evidence`。
缓存未命中仍遵守原调度、组件数和预算上限；没有增加新评估名额。
生成调用数和生成视频秒数的冷成本、实际共享生成消耗继续由原生成账本记录，
不会因为少调用验证器而变成“生成免费”。准入阈值、退化保护和总预算不变。

每个复用结果保留 `scoped_measurement_id` 或 `evaluation_reuse`、原始观察来源、
新候选摘要及 `additional_model_calls=0`。复用不是一次新的独立观察。

每个新评估的 `verification_metadata.scoped_evaluation_reuse` 包括：

- `initial_groups_reused`：局部基础依赖组的复用数。
- `review_components_reused`：增强复核依赖组件的复用数。
- `independent_observations_on_hits`：固定为 0。

局部命中写入 `group-*.reuse.json`，复核命中写入 `*.review-reuse.json`。
保留供诊断工具读取的主机请求计划并标注 `measurement_reuse`，不会伪造新的模型原始响应。
真实提供方调用仍以 `calls.jsonl` 为准；复用计数不等于 token 节省百分比。

## 同步和检查

本地仓库为 `Evolve-video/`。若服务器没有 V41.5/41.6 及最近学习层的依赖，
同步完整 `src/evovideo_skill/`、`scripts/`、`tests/`；说明在 `docs/`。
本次实现涉及 `scoped_evaluation_cache.py`、`conditioning_verifier.py`、
`verifier_review.py`、`scripts/diagnose_verifier_batch.py`、`tests/test_evaluation_v417.py` 和本文档。

**不要覆盖四台当前核心对照所使用的冻结源码，不要在 V41.4 学习目录中强改版本继续。**
本次尚未部署服务器或推送 GitHub。后续新协议对照可复用已有视频，但其评估目录必须独立；
新学习实验仍须按原迁移流程继承生成与复核预算，不能通过新目录重置预算。

同步后先在仓库根目录运行离线测试，需 Python 依赖及 FFmpeg/FFprobe 在 PATH，零模型/生成调用：

```bash
PYTHONPATH=src:tests python -m unittest \
  test_evaluation_v417 test_evaluation_v416 test_evaluation_v414 \
  test_verifier_review test_verifier_identity test_conditioning_partial \
  test_conditioning_cost
```

新版本评估产生记录后，可在已有 `review_dir` 上零调用检查：

```bash
: "${review_dir:?请先设置为新版本复测结果目录}"
PYTHONPATH=src python scripts/diagnose_verifier_batch.py \
  --run-dir "$review_dir" > "${review_dir}.diagnostics.json"
python - "$review_dir" <<'PY'
import json, sys
from pathlib import Path
p = Path(str(Path(sys.argv[1])) + '.diagnostics.json')
d = json.loads(p.read_text())
print('独立评估目录数：', d['unique_judgments'])
print('复用统计：', json.dumps(d['scoped_evaluation_reuse'], ensure_ascii=False, indent=2))
for row in d['judgments']:
    print(row['task_id'], row['seed'], row['status'], row['measurement_coverage'],
          row['scoped_evaluation_reuse'])
PY
```

这项诊断先按 judgment 路径去重；同一结果对应多个 evaluation ID 不重复累计命中。
旧协议目录也可读取，但没有本版本复用记录时计数为零，不能据此声称已改善旧评测。
完整结果仍要检查全片指标、未知范围和准入保护，不能只看缓存命中数或 `complete`。

## 验证范围

新增测试使用真实 FFmpeg 制作“前段相同、末段不同”的视频，覆盖局部未知复用、
全片重新评估、增强复核的负分/未知快照、复用前后账本字节不变，以及基础采样相同
而原始中间帧改变时增强复核失效。另覆盖参考/身份/时间/阈值/模型/提示词失效、
并发只请求一次、损坏条目、传输失败不入缓存和诊断去重。
提供方响应均为测试替身，不是对 Qwen 视觉准确率的验证。

2026-10-18 本地验证：303 项相关回归通过（60.964 秒）。补齐零调用复用与调度审计后，
最终再执行 83 项缓存、调度、整评、快照和诊断测试，全部通过（4.914 秒）。
本次新增 12 项测试。Debug、KS、Nash、net 的 runtime/final 配置均仍为
`repeats=1`、`confirmations=1`；没有运行真实 VLM 请求或 H3 生成。
