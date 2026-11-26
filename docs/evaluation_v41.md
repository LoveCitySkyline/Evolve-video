# V41：从视觉观察到预算内策略选择

当前维护版本：`scoped-evidence-reuse-v41.7`。属性观察：
`isolated-attribute-observations-v1.3`。决策维度：`story-quality-axes-v1`。
V41/V41.1/V41.2 原始协议、提示词及匿名问题 ID 保留用于旧记录回放，不将旧响应重标为新观察。

## V41.7：单轮评估按证据依赖复用

沿用 V41.6 提示词和单轮基础评估，新增 `dependency-scoped-measurements-v1`。
完整规则和检查命令见 [评估复用说明](evaluation_reuse_v417.md)。

- 修改末镜后，未变镜头的局部判断可直接复用；匹配实际输入媒体、时间窗、源任务、
  身份/参考条件、指标契约、模型和提示词版本，不使用任务名或路径长度代替证据。
- 复用完整依赖组及合法复核快照，包含低分和未知。未知不填零，也不重复询问到通过。
- 全片指标照常重评；跨镜指标包括授权前镜上下文。增强复核还校验原始全帧序列，
  不把低 FPS 采样相同误当成高 FPS 复核证据相同。
- 命中不新增模型调用或复核预算预留；生成冷成本、总预算、历史消耗及准入保护不变。
  缓存只在同一运行、同一评估阶段内共享，不增加独立观察数。
- 诊断新增局部初评和复核复用计数；仍须分别查看质量、未知覆盖率、实际验证调用和生成开销。

仅在本地实现；四机冻结的 V41.4 对照保持原版本。新版本使用新的评估目录，
不能直接覆盖旧目录的协议签名后继续。原视频可继续使用，不需要重新生成。

## V41.6：把判定顺序写入实际请求

提示词编译版本为 `scope-stable-prompts-v2`。完整说明见
[评估提示词协议](evaluation_prompt_v416.md)。这次沿用 V41.5 的请求路由与输出契约，
统一当前初评/复核的观察顺序：限定属性和时间 → 绑定对象 → 描述可见事实 → 比较目标
谓词 → 按契约分类/评分 → 检查格式与证据的一致性。

- 只允许相关窗口证据影响局部结论；全片指标仍看完整证据。禁止因后续剧情改变前镜结论。
- 身份依外观定义；位置、形状、张力、运动分别判。错误初态不自动否定后续动作，
  结束状态也不能单独否定早先已完成的动作。空间关系保留指定参照系，不自行加距离阈值。
- 可见反例、遮挡、模糊、采样缺口和媒体缺失分开。未知不填零分；不相关的未知也不能
  覆盖已有的决定性反例。沿用当前程序中的投影、分指标学习、评分和准入逻辑。
- 补上 `boundary_motion` 请求域的专用提示；运动使用边界和授权邻近序列，
  单帧姿态、机械部件运动或模糊本身不能证明目标运动。
- 质量观察明确不考虑成本、奖励和通过门槛；这些由宿主的成本账本与选择器处理。
  没有增加投票、模型调用上限或可用生成预算。
- 历史响应协议及狭窄格式补丁保留原接口。新的提示词文本进入已有缓存指纹，
  不混用旧评估；该版本尚未包含 V41.7 的局部证据复用。

本地离线验证命令：

```bash
PYTHONPATH=src:tests python -m unittest \
  test_evaluation_v416 test_evaluation_v415 test_evaluation_v414 \
  test_evaluation_v413 test_evaluation_v412 test_evaluation_v411 \
  test_evaluation_v41 test_verifier_review test_verifier_identity \
  test_predicate_evidence test_predicate_scope test_criterion_grounding \
  test_physical_motion_isolation test_scoped_judgment \
  test_conditioning_dimension_learning test_conditioning_partial \
  test_conditioning_interactions test_conditioning_cost
```

媒体测试需要 FFmpeg/FFprobe 在 PATH。网络响应均为测试替身；通过不代表 VLM 视觉判断
已稳定。V41.6 暂存于本地，四机核心对照继续使用冻结的 V41.4；不在已有实验中途更换。
提示词对照应预先固定旧视频、人工标签、模型和调用预算，再单独运行，不能反复重试到通过。

本地验证（2026-10-18）：上述 229 项定向测试中先通过 212 项，17 项媒体测试因 PATH
缺 FFmpeg/FFprobe 跳过；加入仓库已有工具后单独补跑，17 项全部通过（20.795 秒）。
最后一次措辞调整后重新执行提示词接口测试 16 项，全部通过。
本轮新增 6 项测试，覆盖真实请求构建、边界运动引用、未知不重试、局部契约/成本隔离、
历史补丁接口、提示词缓存指纹；使用模拟提供方响应，无真实 VLM 或生成调用。

## V41.5：按请求契约选择提示词

本次调整请求接口，不改质量评分、分指标学习、净收益/博弈选择、未知处理、准入条件或生成预算。

- 当前属性观察使用统一的简短公共规则，加上本组实际需要的属性、动作、初始场景、物理连续性规则；依据结构化观察类型选择，不根据任务名称或之前的分数打补丁。
- 当前逐窗口普通指标与全片普通指标各使用自己的格式。全片物理运动保留专用提示和剧情隔离。缺失 assessment 的补丁请求只要求指定补丁，不再叠加完整 criteria 格式要求；无法真实补全时仍允许 cannot_complete。历史事实格式及缺失 credit 补丁保留原接口。
- 输出字段取自已有契约。全片 `response_shape` 现在同时列出校验器要求的非物理 `assessment`、外观 `scope_checks` 和适用的 `observation_basis`，减少“提示给了基础格式、校验还要求另一套字段”的不一致。
- 明确可见反例与真实遮挡/模糊/采样缺口不同；未知不计零分。不根据文字解释猜分或自动改写时间戳。
- 有纠正反馈时才附加纠正规则：结构修正与重新观察分开，无目标分数、不额外增加重试。原有物理判断的具体时间字段错误仍传递给第二次请求。
- 实际发送的请求记录 `prompt_compilation`：路由、文本字节数、系统提示 SHA256、接口协议。新提示词指纹参与缓存键，防止旧结果被误当成新提示词的评测结果。

提示词精简只影响部分文本；没有减少图片、降分辨率或提高请求预算。媒体可能仍是主要 token 开销。
单次 `complete` 证明协议处理完成，不证明视觉判断准确或重复判断稳定。是否改善视觉质量测量仍需固定旧视频与已有人工标签的对照。

本地验证（2026-10-17）：Python 3.12，虚拟环境及 FFmpeg/FFprobe 加入 PATH 后，
全量 1,151 项测试通过（122.936 秒）；最后一次提示词/补丁格式/评估契约定向回归
117 项通过（24.801 秒）。未调用真实验证模型。测试中同时检查实际 DashScope/Gemini
请求的文本、媒体数量、原始契约、未知投影和旧接口兼容性。最初未配置完整 PATH 的
运行出现环境相关失败，恢复运行时后重新运行，没有放宽业务断言来跳过失败。

同步仓库中的 `src/evovideo_skill/`、`scripts/`、`tests/`，说明在 `docs/`。
本次直接修改/新增：`conditioning_verifier.py`、`verifier_prompting.py`、
`scripts/audit_verifier_prompts.py`、`tests/test_evaluation_v415.py`、
`tests/test_scoped_judgment.py` 和本文件。
若服务器还缺上一轮分指标学习代码，应同步上述完整目录。

先做离线检查（零模型、零生成调用）：

```bash
PYTHONPATH=src:tests python -m unittest test_evaluation_v415 test_evaluation_v414 test_evaluation_v413 test_evaluation_v41 test_verifier_review
PYTHONPATH=src python scripts/audit_verifier_prompts.py \
  --run-dir outputs/h3_dimension_learning_vyZFNc \
  > outputs/h3_dimension_learning_vyZFNc.prompt-audit.json
```

然后复用已存在且已提交的测试视频做三个任务的接口回归。保留终端中的 API key，
新目录的日志放在目录外，避免空目录保护将 `tee` 创建的日志认成旧实验：

```bash
set -o pipefail
export CONDITION_FINAL_VERIFIER_MODEL=qwen3.8-flash
review_dir="$(mktemp -d outputs/h3_v415_prompt_canary_XXXXXX)"
PYTHONPATH=src python scripts/recheck_conditioning_outputs.py \
  --run-dir outputs/h3_story350_semantics_v2_RowaH0 \
  --config configs/h3_story350_debug.json \
  --task-file outputs/story350_smoke15_semantics_v2_prepared/story350_h3.json \
  --task-id story350-clay_coil \
  --task-id story350-chain_toy \
  --task-id story350-market_change \
  --seed 42 \
  --output-dir "$review_dir" \
  2>&1 | tee "${review_dir}.log"
PYTHONPATH=src python scripts/diagnose_verifier_batch.py \
  --run-dir "$review_dir" > "${review_dir}.diagnostics.json"
PYTHONPATH=src python scripts/report_evaluation.py --run-dir "$review_dir"
```

复测会调用验证模型，但不生成视频、不补缺失基线，也不改写旧分数。不要将 V41.5
直接 `--continue` 到旧学习目录；协议变更后不能混用旧评估缓存。先在独立复测目录检验接口。
发生传输错误时，同版本同配置可在原复测命令增加 `--resume` 复用已完成评估，不必换目录重做。

对照先固定模型、视频、seed、媒体设置和预算，查看 `invalid_response`、未决覆盖率、
额外纠正/复核次数、真实调用 token/耗时，再对已有人工标注看误判。不要以通过率提高作为
准确率提高，也不要用这些开发视频报告 heldout 方法收益。需要检验波动时，再用预先固定的
小子集独立重复一次；不挑选“更好看”的回答，不在每个生产样本上新增循环投票。

## V41.4：纠正请求保留时间字段错误

Flash 的 `market_change / seed=123 / group=7` 全片运动判断两次引用了窗口结束点：
`[0,3,6]` 不符合 `[0,6)`，`[6,9,12]` 不符合 `[6,12)`。调度器明确以
`format_reassessment_exhausted` 放弃该项；不是预算不足，也不是逐窗口评分缺失。

发现的程序缺口：全片路径创建第二次请求时覆盖了具体反馈，只保留“重新判断”的通用指令。
现在时间字段错误带有结构化字段路径、窗口编号、半开区间和允许的前窗口边界上下文，
并进入已有的那一次纠正请求。请求的时间契约同时从实际媒体清单提取首尾帧时间，
例如 `5.958333`、`11.958333`；不计算替代时间，不自动改写模型引用，也不把边界静帧当成
完整运动证据。旧回答的分数、解释、剧情文字不作为新判断的参考答案。

仍然最多初评一次加纠正一次；继续失败则保留未知，不额外开启复核循环。真实负分和
证据不足均允许，局部正分不能覆盖未知的全片连续性。质量门槛、生成预算、净收益及博弈选择不变。
此改动修复了反馈链路，离线测试不能保证 Flash 下一次返回有效引用或视觉判断准确。

验证：45 项定向回归通过；使用仓库 Python 3.12 虚拟环境及已有 FFmpeg/FFprobe 后，
全量 1,099 项测试通过（104.360 秒）。初次系统 Python 运行因媒体工具不在 PATH 而失败，
没有通过修改测试或放宽断言绕过。未调用真实验证模型。

同步 `src/evovideo_skill/` 和 `tests/`（说明在 `docs/`）。不用重建素材，也不用重跑整个批次。
先运行离线回归，再用旧视频只重测问题组，最多两次模型调用：

```bash
PYTHONPATH=src:tests python -m unittest test_evaluation_v414 test_criterion_grounding test_physical_motion_isolation test_evaluation_policy
set -o pipefail
export CONDITION_FINAL_VERIFIER_MODEL=qwen3.8-flash
probe_dir="$(mktemp -d outputs/h3_v414_motion_probe_XXXXXX)"
PYTHONPATH=src python scripts/recheck_verifier_group.py \
  --judgment-dir outputs/h3_v413_flash_seeds123456_rxx4wO/verifier/final/judgments/64f3ea8472b54fe083ba1c2186aba5d1892c8c011c550e6c85746105922ba525 \
  --group 7 \
  --config configs/h3_story350_debug.json \
  --task-file outputs/story350_smoke15_semantics_v2_prepared/story350_h3.json \
  --output-dir "$probe_dir" \
  2>&1 | tee "${probe_dir}.log"
cat "$probe_dir/summary.json"
```

单组结果不改写旧批次，也不构成整视频重新验收或方法收益。不要用 V41.4 对旧 V41.3 目录
执行整批 `--resume`，或手改缓存协议。若单组通过，再决定是否需要完整的新版本复测。

## V41.3：统一依赖隔离、分类入口和诊断

这次针对 Flash 三任务运行中已证实的通用路径问题修复，不为某个任务写特殊判分规则。

- **身份依赖按实际观察问题计算。** A 的动作只依赖它实际涉及的人物；另一个未出现的
  人物、非目标状态选项，不能令该动作自动失效。物体位置、形状及不包含人物角色命题的
  物理连续性不会因为一个身份绑定未知而被整组清空。明确依赖身份的命题仍保持未知。
- **共享事实在同一次回答内统一隔离。** 先校验整个原始响应，再隔离依赖未确认人物的
  问题及所有消费者。原始回答不修改；独立事实（包括负分）保留。身份错绑不会被自动
  交换标签、反转分数或用别轮结果补齐。全局身份判断有问题也不覆盖已单独绑定的局部事实。
- **初评与自动复核采用同一处理。** 依赖隔离后的合法未知可以作为完整复核快照的一部分，
  不再因为一个身份未知退回整个旧快照。仍未知的指标不给数值，也不进入学习收益。
  复核预算、确认次数、每次最多一次格式修正保持原上限；不新增 Max 后备模型。
- **取消新接口里含混的 `not_visible` 分类。** 可见反例、遮挡、语义模糊、采样缺口、媒体
  缺失分别表达。旧响应重放仍按旧协议处理。若模型仍返回 `not_visible`，兼容为未知并记录
  `classification_audits`，不让整组报错、不额外调用、不通过解释文字猜分。真实遮挡绝不
  因此变成零分；同次回答里独立可用的测量继续保留。
- **诊断与运行统一。** 离线回放使用同一依赖投影；诊断新增 `identity_audits` 与每段独立
  视频的 `measurement_coverage`。身份错误的尝试历史与最终问题分别列出，防止把已解决的
  初评错误再次当成最终失败。全局动作汇总保留 `identity_unresolved` 的实际原因。

仍使用 Flash、600 秒请求超时、一次网络尝试，保持生成调用数/视频秒数预算、净收益、
KS/Nash、质量底线和退化保护。合法负面质量结果可供优化；不完整测量仍不记为零收益样本。

这是程序正确性修复和观察接口消歧，**没有证明 Flash 的视觉准确率或重复稳定性提高**。
如果新一批仍有真实遮挡或模型识别不稳，运行应保存未知并继续其他任务，不应为追求
`complete` 一直重投票或放宽验收。下一次只做第 6 节固定三任务验证，统一分析结果。

验证记录：本地全量 1,095 项测试通过；末次身份兼容处理后的 90 项相关回归通过。
Debug、KS、Nash、net 四配置分别静态编译全部 350 条任务，模型调用为 0。覆盖隔离、
共享事实一致性、缓存、自动复核、快照、旧协议回放、质量/预算保护及诊断；未进行真实视觉验证。

本次修改需要同步 `src/evovideo_skill/`、`scripts/`、`tests/`；说明在 `docs/`。
已经同步 Flash/600 秒配置的服务器无需再改配置。原始 benchmark、素材和生成代码不变。
旧目录属于 V41.2，不能改写 protocol 后接着跑 V41.3，也不用重新生成视频。

## Story350 默认 verifier 切换到 Qwen3.8 Flash

`h3_story350_debug/ks/nash/net.json` 的 runtime、final 和 runtime.vlm_model 统一使用
`qwen3.8-flash`，自动复核沿用当前模型，没有配置 Max 后备。默认生成实验输出目录增加
`_qwen38_flash` 后缀。切换 Flash 本身不改变评分、采样、复核次数、质量保护或生成预算。

官方 [模型说明](https://help.aliyun.com/zh/model-studio/qwen3-8-flash)确认该 ID 支持图像、视频
与结构化输出。[思考模式说明](https://help.aliyun.com/zh/model-studio/deep-thinking)表明 Flash
默认开启思考；传输层现在与 Max 一样显式发送 `enable_thinking=false`，请求审计文件也记录
此字段。只修改模型名而不同步代码会遗漏这个设置。接口模拟测试覆盖整段视频、27 张帧图
及 60 张增强复核图的实际请求体，不构成真实服务连通性或视觉准确率验证。
原生图视频适配器同时增加 Flash 白名单支持。90 项相关回归测试通过；debug、KS、Nash、
net 四配置各静态编译全部 350 条任务，runtime/final 均解析为 Flash，未调用真实模型。

换 Flash 主要降低 token 单价；相同图像数量和分辨率仍需要视觉输入 token，模型实际
分词量也可能不同。此次未降低采样，不预先承诺总费用或准确率。同一地域、业务空间的
Key 是否可用取决于其模型权限和计费状态；上一轮 `Arrearage` 需要先处理，换模型不会
自动解除欠费。沿用已工作的 DashScope 接入域名。

同步 `src/evovideo_skill/`、`configs/`；测试及说明在 `tests/`、`docs/`。
在服务器原终端显式覆盖可能遗留的 Max 模型环境变量：

```bash
export CONDITION_RUNTIME_VERIFIER_MODEL=qwen3.8-flash
export CONDITION_FINAL_VERIFIER_MODEL=qwen3.8-flash
export VLM_MODEL=qwen3.8-flash
PYTHONPATH=src:tests python -m unittest test_qwen_video_verifier
```

Flash 评估使用新的输出目录，例如 `outputs/h3_v412_flash_canary_XXXXXX`，不能对 Max
目录使用 `--resume`。复用原生成视频即可，分数分别保存；不同模型的结果不能拼成同一
次实验。本文第 6 节给出了固定三任务复测命令。

### Flash 读取超时的处理

服务器的 `h3_v412_flash_canary_dvsNje` 在第 1 组（27 张图）两次等待 HTTP 响应头均
超过 180 秒。此处没有收到模型判断，属于传输失败，不是评分或 JSON 校验冲突。
日志不足以区分服务排队、推理耗时、代理或网络延迟，也不能确认超时请求是否已计费。

四套 Story350 配置现在显式设定 runtime/final 的 `timeout_seconds=600`、
`max_attempts=1`（一次请求，零次自动重试），减少相同多图请求在超时后被重复提交。
这只是更长的 socket 等待上限，不是服务成功保证或整体运行时限。自动复核也改为使用
该超时配置，受原有每视频 600 秒剩余复核预算约束；其取证耗时、已消费及未完成的时间
预留仍记账，不能重启清零。评分、输入图片和生成预算不变，也不扩大复核总预算。

本次必须同步 `configs/` 和 `src/evovideo_skill/`，回归用 `tests/`，说明用 `docs/`。
旧目录的不可变 profile 仍是 180 秒/两次尝试；更改后请新建例如
`outputs/h3_v412_flash_timeout600_XXXXXX`，不能对旧目录使用 `--resume`，也不要手改
旧 `recheck_protocol.json`。复用原有生成视频即可；新的评测请求会再次消耗 API 额度。
若仍然超时，应保留 `calls.jsonl` 和请求审计核查实际请求大小/等待时间及服务状况，
不要循环新建目录或继续增加自动重试。

本次 90 项相关测试通过，覆盖实际请求参数、超时零自动重试、复核纠正路径和共享时间
预算记账；均为本地测试，不代表服务器延迟已经恢复。

## V41.2：状态中的角色编号消歧

V41.1 离线快照审计有 8 个可提交组件，其中 4 个完整、4 个仍未知。这不代表 8 段视频
评测完成，也未更新任何旧结果。原已 resolved 的 4 组并非新恢复的测量。
原暂缓的 market_change 第 1 镜可保留事件、起始位置和该镜 action alignment 的测量，
但其末状态和第 2 镜动作仍未知，不能因此认为全片 action alignment 已确定。

审计还暴露了起始 token.location 从 0 到 1 的可疑翻转。按已知请求目录重建得到同一
问题 ID `o_4f7829ec893d7eb9`，其问题是 `token.location equals 'A hand'`；保存的响应却以
“在 actor B 手里”支持它。这是问题与回答的语义矛盾，不是视觉真值验证。现有 JSON、
引用和外观绑定校验无法发现所有此类错误，`snapshot_committable` 也不保证判断正确。

新编译器将**结构化状态**里已在原始身份注册表声明的角色编号显式写为 `ACTOR[A]`、
`ACTOR[B]`，并附上各自的 appearance_id。`A hand` 因而成为 `ACTOR[A] hand`，明确表示
A 的手而非任意一只手。角色自身属性如 `A.location` 同样消歧，所有候选值一视同仁，
不泄露目标选项。未声明的形状字母（如 V shape）、普通小写冠词、setup/事件自然语言
保持不变；原始 benchmark、主机端命题、目标映射和旧分数也保持不变。

这项修改减少源语言歧义，**不构成通用语义验证器，也不能保证模型不再答非所问**。
不添加新的响应字段、投票轮数或基于文字自动反转分数的规则。未进行真实模型复测前，
不能宣称视觉准确率或覆盖率提高。共享持有、遮挡和身份模糊仍由模型观察，允许未知。

同步 `src/evovideo_skill/`、`scripts/`，回归测试及说明在 `tests/`、`docs/`。
配置、benchmark、准备素材及 H3 权重没有变化。先运行零 API 检查：

```bash
PYTHONPATH=src:tests python -m unittest test_evaluation_v412 test_evaluation_v411 test_evaluation_v41 test_verifier_identity
PYTHONPATH=src python scripts/check_evaluation_contract.py \
  --config configs/h3_story350_debug.json \
  --task-file benchmarks/story350/story350.json \
  > outputs/evaluation_v412_contract.json
```

预检的 `actor_bound_state_hypotheses` 记录实际消歧的问题数量（包含非目标候选，不是
视频数）。若进行付费验证，沿用本文预先固定的三任务、seed=42，只运行一次并使用
新的 `outputs/h3_v412_canary_XXXXXX` 目录。旧快照不重新标为 V41.2 结果。

V41.2 本地全量 1081 项测试通过；debug 配置对全部 350 条 Story350 任务静态编译通过。
其中 162 条任务含角色状态表达，final 请求共 2302 个带角色绑定的状态候选问题。
未调用真实评估模型或 H3；这些检查不衡量视觉准确率。

## V41 固定三任务复测后的修正

这批运行没有最终格式错误，但三个独立判断中两个暂缓。测试通过并不代表视觉测量
足以支撑学习；也不能把自动暂缓正常工作当成评估已稳定。

已确认两处协议/实现问题及一类模型分类问题，统一修正如下：

1. **复核有效但不完整，不能整组丢失。** 配置固定为
   `auto_review.commit_policy=validated_snapshot`，仅用于一次增强复核。
   格式、引用、身份和共享事实一致性均通过后，整体采用该次复核快照，连同未知和
   相比初评降低的分数一起采用；禁止跨轮挑选各指标的有利结果。完整性与快照提交分开，
   仍未知的视频不会因此获得学习收益或策略准入。冲突、无效响应和不足确认仍保留初评。
   旧的 `resolved_only` 及双确认机制保留，双确认不能配置此单次快照策略。
2. **动态状态需要短序列。** 对状态命题中明确的 moving/rotating/spinning/rolling/
   flowing/swinging/oscillating/vibrating 词，使用同镜边界向内 0.5 秒邻域估计局部运动。
   已知判断必须引用完整边界及至少一个不同时间的邻近样本；同时间裁剪不算第二帧，
   中后段动作不能代替前边界运动。静态形状、位置仍用精确边界。此规则是保守词法路由，
   不覆盖所有自然语言时态，也不由程序判断物体是否运动。实际观察定义记录在
   `temporal_measurement` 和 `measurement_overrides` 中；它不是瞬时速度的精确测量。
3. **可见未完成与看不清分开。** 恢复完整动作在指定窗口内的完成语义，说明已识别物体
   的明确错误位置可构成反例；对象混淆、遮挡和实质采样缺口仍未知。最终状态单独不能
   排除更早完成过动作。程序不根据模型文字或另一选项的分数自动把未知改为失败。

不增加调用轮数，不改变生成预算或净收益/KS/Nash 目标。三任务记录并不能证明视觉
准确率已提高，修正后的真实覆盖率也尚未测得。

同步代码后，首先复用**已有决定文件**作零模型调用审计，不重跑三任务：

```bash
PYTHONPATH=src python scripts/audit_review_snapshots.py \
  --run-dir outputs/h3_v41_canary_DCgHHX \
  > outputs/h3_v41_canary_DCgHHX.snapshot-audit.json
```

此审计报告哪些初评未知项已有合法的复核测量、哪些原已知项会变成未知、哪些数值会
改变。它只比较提交策略，不更新原结果、不补判视觉证据、不重新验证原请求的全部
引用/身份，也不能据其组件计数宣称整段评估已完成。历史数据不能回放出新提示词的回答。
自动诊断新增 `review_snapshot_commits`，明确记录完整快照采用与评估暂缓的区别。

V41.1 本地全量 1076 项测试通过，最后诊断/预检衔接后的 48 项相关测试通过。
debug、KS、Nash、net 四配置各静态编译 350 条任务；每种配置的 final 请求共识别出
156 个边界运动候选问题（包括非目标候选，不是 156 个独立任务）。未调用真实模型。

这次同时修改观察、汇总、预算可行性和策略选择，保留净收益对照。
不是将旧视频改判为通过，也不是保证多模态模型不再犯错。

```mermaid
flowchart TD
  A[冻结原任务、身份、时间窗口、预算与评分协议] --> B[生成基线和条件策略候选]
  B --> C[固定窗口、首尾帧、带时间戳样本与媒体校验]
  C --> D[观察独立属性、动作和实际物理连续性]
  D --> E{证据与响应有效?}
  E -->|格式错误| F[相同证据最多纠正一次]
  F --> E2[保留有效观察或明确暂缓]
  E -->|证据未知| G[有额度且影响决策时自动复核]
  G --> E2
  E -->|有效| H[程序投影原始指标和必需条件]
  E2 -->|仍未知| I[保存证据和成本，不计收益，继续其他任务]
  E2 -->|有效| H
  H --> J[六个质量维度 + 冷启动生成成本]
  J --> K[逐 seed 硬预算、质量底线、已通过条件保护]
  K --> L[基线 / A / B / AB 配对实验与正负交互]
  L --> M[净收益 或 Pareto + KS/Nash 选择]
  M --> N[训练记忆 → 独立验证准入 → 冻结 → 测试]
```

## 1. 限制模型跨指标推断

原来模型同时读到完整剧情、目标状态和多个指标，容易用“在手里”否定“直泥条”，
或将起点错误当成后续动作不存在。现在 Story350 的源事实请求采用独立观察接口：

- 对状态属性，程序从同一任务的声明中收集该属性的候选值，以匿名问题 ID 提交。
  每个当前边界都询问同一组值，不标记当前期望值。候选可重叠，不强迫单选。
- 模型仅返回 `basis/confidence/evidence/evidence_refs`。程序私下把目标问题映射回原指标。
  另一个候选成立，不能自动把目标判为不成立；目标未知也不能由其他候选补齐。
- 动作保留原句及明确的 while/without/before 等限定；初始 setup 只保留其原句。
  这些仍是命题判断，并非一个经过标定的通用视觉事实抽取器。
- 实际发送的源事实文本只包含观察问题、媒体目录和身份契约，不含完整任务、
  生成提示、阈值、权重、目标映射或收益。普通全局质量指标仍使用各自的原有评估路径。

`*.wire-request-N.json` 是这类请求实际发送的文本；`*.request-N.json` 保留主机侧
完整上下文供离线回放；`*.host-projection.json` 保留目标映射。原始响应不被改写。
更多候选可能增加输出 token；不增加调用轮数，不代表费用必然下降。

`state_flow` 在本协议中明确改为**实际物理连续性**：比较前一镜实际末帧、当前首帧和
当前运动轨迹。错误起点、目标未达成不单独构成跳变；实际消失、复制、无解释重置才是
连续性问题。预期状态和动作另行评估，仍是必需条件。
这是版本化的测量定义调整，写入 `measurement_overrides`、验收和报告；不修改原始任务文件。
新旧协议的连续性分数不能直接合并。

## 2. 固定质量维度，保留细项保护

KS/Nash 配置使用 `bargaining.metric_source=axes`：

| 决策维度 | 汇总方式 |
|---|---|
| 身份 | 身份、服装、跨镜身份指标取最小值 |
| 场景 | 背景保留、场景几何取最小值 |
| 运动与连续性 | 运动质量与各镜实际连续性均值取最小值 |
| 视觉质量 | 原视觉质量指标 |
| 动作 | 主机按原事件、义务和顺序汇总的 action alignment；不再给其子项额外投票 |
| 状态 | 每镜 pre/post/invariant 内求均值，阶段等权，再分镜等权 |

只使用原合同声明的成员。缺失成员保留未知，不能丢掉后重新求平均。
这些是明确的维度权重设计，不代表六个统计独立或已标定的潜在因子。
原始全部指标仍保留，必需条件、已通过约束和局部窗口退化保护继续生效。
`quality_axes` 同时写入执行记录、最终评分与 HTML/JSON 报告。

## 3. 成本和博弈规则

- 调用次数、生成视频秒数按从头执行整张图计价；缓存命中不降低部署成本。
  实际搜索预留预算、失败调用、评估调用、token 和客户端耗时分别记录。
- 硬成本上限与质量底线逐 seed 检查。一个 seed 超限不能靠其他 seed 平均掩盖。
- 质量和成本参考点在运行前固定，新增候选不改变老候选的归一化值。
  调用数与视频秒数合成一个保守成本参与方，避免相关成本重复投票。
- KS 主目标是最大化最差归一化达成度；当聚合主目标相同，且任何配对 seed 的主目标
  都未退化时，允许使用 log-Nash 改进作次级比较。单独阈值为 `min_tiebreak_gain`，默认 0.01。
  原有质量、逐指标、必需条件保护和配对支持检查仍须通过。
- 主目标增益和 log-Nash 增益分别报告。记忆检索使用有界 `tanh(log-Nash 增益)` 信号，
  不将它称作质量增益；混合层级的检索均值不是实验效应量。验证按各比较的层级阈值判断。
- Nash 模式和原净收益模式均保留。`h3_story350_net.json` 关闭 bargaining，仍按原质量
  收益减成本惩罚选择；它与 KS/Nash 使用相同新评估接口，便于公平对照。

这仍是有限离散候选上的约束协商启发式，不是已证明的全局最优或经典公理化博弈均衡。
log-Nash 在零达成度使用既有的固定 `1e-12` 数值下限，其增益对该约定有依赖。
当前成本代理也不等于 GPU 秒或金额；未测量部分保持空值。

## 4. 条件组合如何沉淀

同一任务和 seed 上评估共同基线、A、B、AB，记录每个原始指标和 `axis.*` 的
`Q(AB)-Q(A)-Q(B)+Q(base)`，以及调用数、视频秒数和净收益交互。
预算、可行性和正负影响与图结构一起保存。正交互不自动让 AB 获得准入；它仍需相对
当前策略有支持的改善并通过保护检查。未知实验保留排除记录，不当作零增益样本。
配对记录还检查评估协议、观察协议和 profile 相同，禁止混入不同模型或采样配置的分数。

训练用于发现经验，验证用于准入，测试阶段先提交视频再评分。调试集和旧视频复测用于
开发诊断，不能拿来宣称 held-out 增益。用户已看到且用于修改方法的任务不再是干净测试集。

## 5. 有界运行，减少逐例手工修正

继续使用一次初评、最多一次格式修正和预算内复核。合法低分不触发重投票；遮挡允许未知。
耗尽预算仍未知的结果自动暂缓、不学习、不准入，继续其他任务，不需要人工逐个解锁。
接口欠费、媒体损坏、配置不一致仍应停止，避免把系统故障当成视频低质量。

固定预检脚本 `check_evaluation_contract.py` 与生产使用相同契约编译函数，覆盖全部任务，
检查六维目标、源事实投影和调用上界。它不调用模型，也不把缺少媒体的静态编译当视觉验证。
不要重复新建目录付费重评，直到结果变好；一批固定任务一次运行后统一看覆盖率、格式失败、
质量、预算和排除比例。若有系统性问题，保存整批响应作回归，不再只贴单个失败任务改提示。

## 6. 同步与固定验证步骤

V41.3 同步 `src/evovideo_skill/`、`scripts/`、`tests/`，说明同步 `docs/`。
若尚未同步 Flash/600 秒配置，再同步 `configs/`；测试目录用于零 API 回归。原始 benchmark 和已准备素材未改。
以下命令在服务器仓库根目录执行，沿用已配置的模型、API key 和 H3 服务环境。

先离线检查整个 Story350（无需 key）：

```bash
set -o pipefail
mkdir -p outputs
PYTHONPATH=src python scripts/check_evaluation_contract.py \
  --config configs/h3_story350_debug.json \
  --task-file benchmarks/story350/story350.json \
  > outputs/evaluation_v413_contract.json
PYTHONPATH=src:tests python -m unittest test_evaluation_v413 test_evaluation_v412 test_evaluation_v411 test_evaluation_v41 test_verifier_identity
```

随后只做一次预先固定的三任务、seed=42 复测。先 dry-run 查看本机可用视频，再执行。
这一步会调用付费 verifier，不调用 H3；旧结果不变，缺失基线仍明确缺失。

```bash
export CONDITION_RUNTIME_VERIFIER_MODEL=qwen3.8-flash
export CONDITION_FINAL_VERIFIER_MODEL=qwen3.8-flash
review_dir="$(mktemp -d outputs/h3_v413_flash_canary_XXXXXX)"
recheck_args=(
  --run-dir outputs/h3_story350_semantics_v2_RowaH0
  --config configs/h3_story350_debug.json
  --task-file outputs/story350_smoke15_semantics_v2_prepared/story350_h3.json
  --task-id story350-clay_coil
  --task-id story350-chain_toy
  --task-id story350-market_change
  --seed 42
  --output-dir "$review_dir"
)
PYTHONPATH=src python scripts/recheck_conditioning_outputs.py "${recheck_args[@]}" --dry-run
PYTHONPATH=src python scripts/recheck_conditioning_outputs.py "${recheck_args[@]}" \
  2>&1 | tee "$review_dir.log"
PYTHONPATH=src python scripts/diagnose_verifier_batch.py --run-dir "$review_dir" \
  > "$review_dir.diagnostics.json"
PYTHONPATH=src python scripts/report_evaluation.py --run-dir "$review_dir"
```

首轮日志写到 `"${review_dir}.log"`，位于结果目录外，避免 `tee` 提前写文件触发空目录保护。
命令意外中断时只在协议和配置完全相同时使用 `--resume`，不要反复新建目录重复计费。

报告中的 `complete` 表示评估完成，`failed` 可以是有效的负面质量证据；不要求视频全部通过。
明确未知允许自动暂缓。反复出现无效响应、身份错绑、越界证据或大量暂缓时，不扩大付费实验，
先统一诊断该批次。单次结果一致不证明模型重复稳定或视觉判断正确。

确认流程和覆盖率可用于实验后，新建生成运行目录；不要复用旧学习状态或旧分数：

```bash
run_dir="$(mktemp -d outputs/h3_story350_v413_debug_XXXXXX)"
run_args=(
  --config configs/h3_story350_debug.json
  --task-file outputs/story350_smoke15_semantics_v2_prepared/story350_h3.json
  --phase all --test-protocol both
  --candidate-review-policy skip-experiment
  --output-dir "$run_dir"
)
bash scripts/run_h3_conditioning_graph_search.sh "${run_args[@]}" --dry-run
bash scripts/run_h3_conditioning_graph_search.sh "${run_args[@]}" 2>&1 | tee "${run_dir}.log"
PYTHONPATH=src python scripts/report_evaluation.py --run-dir "$run_dir"
```

这是 smoke15 开发运行，不是完整 350 条正式实验。正式净收益/KS/Nash 对照应分别使用对应
配置、相同冻结素材与配对 seed、独立输出目录和未用于调试的测试任务。

## 验证边界

本地回归覆盖实际请求隔离、属性候选与目标投影、遮挡不补分、动作与状态/连续性独立、
自动复核上限、离线回放、六维汇总、逐 seed 硬约束、KS 次级比较、净收益保留和组合交互。
全量测试 1065 项通过，末次衔接改动后的相关测试 38 项通过。debug、KS、Nash、net 四种
配置各自完成 350 条原始任务的静态契约编译。旧连续性评分只作旧版诊断，不会重标为
新定义的物理连续性。本地没有调用真实 Qwen、Gemini 或 H3。
评估模型偏差、真实视觉准确率、实际费用下降和策略迁移收益仍需固定样本验证；不能用测试
通过替代这些证据。可选择少量盲评作离线校准，不需要每次运行都人工复核。
