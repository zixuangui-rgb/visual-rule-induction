# Qwen3.5-9B Switch-Door RGB→Rule Thinking 配对与 LoRA 实验报告

> 状态：`NOT_RUN | PARTIAL | COMPLETED | INVALID`
>
> 本模板必须在正式运行后由机器结果填充并由执行者复核。不要删除没有成功的行；不可用项写 `N/A` 并说明原因。
>
> “单 seed engineering pilot”只适用于 formal 前另开、预先声明的独立
> exploratory phase。当前 formal v3 若缺任一 frozen mode、seed、condition、
> 已登记的 frozen-off/LoRA rule-use 或固定分母，状态只能是
> `PARTIAL/INVALID`，不能降级后仍标 `COMPLETED`。

## 1. 一句话结论

`CHECK_REQUIRED`

结论类型：

- [ ] Frozen 出现预注册原生视觉信号
- [ ] Frozen 未出现预注册信号
- [ ] Thinking-on 相对 thinking-off 出现预注册配对增益
- [ ] Thinking-on 未出现预注册配对增益
- [ ] LoRA 出现预注册稳定增益
- [ ] LoRA 未出现预注册稳定增益
- [ ] Ceiling effect
- [ ] 实验无效，不能作模型结论
- [ ] 独立 exploratory phase 仅完成单 seed engineering pilot

## 2. 运行身份

| 字段 | 值 |
|---|---|
| protocol_id/version | `CHECK_REQUIRED` |
| release_signature | `CHECK_REQUIRED` |
| formal phase root | `CHECK_REQUIRED` |
| Git commit | `CHECK_REQUIRED` |
| dirty diff hash | `CHECK_REQUIRED` |
| model ID | `CHECK_REQUIRED` |
| model revision | `CHECK_REQUIRED` |
| model/Processor hashes | `CHECK_REQUIRED` |
| stage adapter factory/source hashes | `CHECK_REQUIRED` |
| preparation phase root/signature binding | `CHECK_REQUIRED` |
| prepared path | `CHECK_REQUIRED` |
| runs path | `CHECK_REQUIRED` |
| start/end time | `CHECK_REQUIRED` |
| operator/automation | `CHECK_REQUIRED` |

Git commit 与 dirty diff hash 只作为 run 审计元数据；正式 release 的代码
身份以科学源码逐文件 SHA-256 为准。若服务器同步方式没有 Git 元数据，应
写 `NOT_AVAILABLE` 并保留同步包/源码 manifest，不得伪造 commit。

## 3. 环境

| 项目 | 实际值 |
|---|---|
| OS/kernel | `CHECK_REQUIRED` |
| Python | `CHECK_REQUIRED` |
| PyTorch/CUDA/driver | `CHECK_REQUIRED` |
| Transformers | `CHECK_REQUIRED` |
| PEFT/Accelerate | `CHECK_REQUIRED` |
| GPU 名称/数量/显存 | `CHECK_REQUIRED` |
| BF16 | `CHECK_REQUIRED` |
| attention backend | `CHECK_REQUIRED` |
| Processor revision/template/preprocessor hash | `CHECK_REQUIRED` |
| pre-Processor resize / padding / packing / truncation | `CHECK_REQUIRED` |
| scheduler/container | `CHECK_REQUIRED` |
| formal offline | `CHECK_REQUIRED` |
| stable environment-lock revalidation | `CHECK_REQUIRED` |
| maximum 8-action/9-frame BF16 smoke | `CHECK_REQUIRED` |
| T20：非 final 最大输入 20 次 frozen inference | `CHECK_REQUIRED` |
| T50：Stage A 后正式 G5 前 50 optimizer steps | `CHECK_REQUIRED` |

环境适配：`CHECK_REQUIRED`

科学协议偏差：`CHECK_REQUIRED`

## 4. 数据与 gates

### 4.1 数量

| Split | 预期 group/episode | 实际 group/episode | 四配置平衡 |
|---|---:|---:|---|
| calibration | 4 / 16 | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| train | 64 / 256 | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| dev | 16 / 64 | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| final | 32 / 128 | `CHECK_REQUIRED` | `CHECK_REQUIRED` |

Perception fixtures：`CHECK_REQUIRED / 32`

Agent-on-switch fixture 构成：红开关 `CHECK_REQUIRED / 16`；蓝开关
`CHECK_REQUIRED / 16`；四种门状态是否在两类中平衡：`CHECK_REQUIRED`

### 4.2 Gates

| Gate | 门槛 | 结果 | Pass |
|---|---|---:|---|
| G0 | executor/replay/balance 全通过 | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| G1 | unique compatible rule = 100% | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| G2 | leakage/split/shortcut 全通过 | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| G3 thinking-off | parse ≥31/32；三字段各 ≥30/32；联合 exact ≥29/32 | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| G3T thinking-off | parse ≥15/16；三 transition 字段各 ≥30/32；联合 exact ≥14/16 | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| G4 thinking-on calibration | Oracle ≥15/16 | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| G4 thinking-on dev | Oracle ≥58/64 | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| G5 in-memory | parse/exact 16/16 | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| G5 reload | parse/exact 16/16 | `CHECK_REQUIRED` | `CHECK_REQUIRED` |

G5 selection unit（必须为 4 个完整 scenario group）：`CHECK_REQUIRED`

G1 compatibility distribution：`CHECK_REQUIRED`

组内最终完整 public state/PNG hash 一致：`CHECK_REQUIRED`

Split/leakage 摘要：`CHECK_REQUIRED`

### 4.3 Held-out transition QC

| 确定性 QC | 预期 | 实际 |
|---|---:|---:|
| private-probe episodes checked | 464 | `CHECK_REQUIRED` |
| private probes checked | 1,856 | `CHECK_REQUIRED` |
| private history overlap | 0 | `CHECK_REQUIRED` |
| private duplicate signature | 0 | `CHECK_REQUIRED` |
| rule-use rows checked | 16 | `CHECK_REQUIRED` |
| rule-use history overlap | 0 | `CHECK_REQUIRED` |

这些计数只证明探针相对可见 history 是 held-out，不是独立样本量。报告可把
四个 correctness 的 episode 内平均作为诊断 accuracy；正式 LoRA 一致性门
使用 `private_probe_episode_success`：4/4 才记 1，任何部分命中都记 0，
再在 scenario group 内平均。当前 probe 构造下该量与 Rule Exact Match
数学等价，所以不得把它写成独立的规则使用证据；独立 Qwen rule-use subset
另行报告为小样本诊断。

## 5. Stage A 审计

| 项目 | 结果 |
|---|---|
| Stage A completed before optimizer step | `CHECK_REQUIRED` |
| trainable parameters | `CHECK_REQUIRED`，必须为 0 |
| LoRA/adapter modules | `CHECK_REQUIRED`，必须为 0 |
| dtype/quantization | `CHECK_REQUIRED` |
| deterministic decoding/retry=0 | `CHECK_REQUIRED` |
| both frozen modes completed | `CHECK_REQUIRED` |
| thinking requests / closed / budget-exhausted / invalid-answer | `CHECK_REQUIRED` |
| infrastructure failures | `CHECK_REQUIRED`，正式完成时必须为 0 |
| completed-arm journals | `CHECK_REQUIRED`，仅审计；不得用于评分/resume |
| fixed denominator | `CHECK_REQUIRED / 128` |

Stage A summary 必须在任何 optimizer 运行前包含 frozen on−off 组级
bootstrap、thinking-on 相对最强因果负对照的组级 bootstrap 与预注册决策；
FINAL_EVALUATION 必须从原始 predictions 重算并逐字段相等。若 G5 失败，
partial report 仍需带出这份 Frozen 推断及其 source path/hash。

## 6. Frozen final

以下六条件表必须分别填写 thinking-off 与 thinking-on，不得合并：

Frozen mode：`CHECK_REQUIRED`

| Condition | Parse | Rule Exact Match | Mapping acc | Response acc |
|---|---:|---:|---:|---:|
| Normal-RGB | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Oracle-symbolic | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Blank-image | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Final-frame-only | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Action-shuffle | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Cross-episode | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |

Frozen 强负对照最大值（Blank/Final-only/Cross）：`CHECK_REQUIRED`

Frozen Normal margin：`CHECK_REQUIRED`

Thinking-on − thinking-off Normal paired delta：`CHECK_REQUIRED`

Paired group 95% interval：`[CHECK_REQUIRED, CHECK_REQUIRED]`

Mean paired gain ≥10pp：`CHECK_REQUIRED`

Thinking-on Normal Exact ≥50%：`CHECK_REQUIRED`

Thinking-on strong-negative margin ≥15pp：`CHECK_REQUIRED`

Thinking-on control-margin paired interval lower >0：`CHECK_REQUIRED`

Thinking-on reasoning tokens/latency/close rate/budget exhaustion：`CHECK_REQUIRED`

Action-shuffle 诊断差：`CHECK_REQUIRED`（不进入 15pp 硬门）

Frozen signal 判定：`CHECK_REQUIRED`

Ceiling effect：`CHECK_REQUIRED`

Confusion matrix：

```text
CHECK_REQUIRED
```

## 7. LoRA non-thinking 训练

精确 target module list/hash：`CHECK_REQUIRED`

Trainable 参数：`CHECK_REQUIRED`

Optimizer/scheduler：`adamw_torch, betas=(0.9,0.999), eps=1e-8, linear`；实际核查：`CHECK_REQUIRED`

Shuffle/world size：`scenario_group_block, C0→C3, world_size=1 per seed`；实际核查：`CHECK_REQUIRED`

Training-result 独立重算（eval steps/data order/optimizer/checkpoint
state/serialization/selector）：`CHECK_REQUIRED`

最终 `final_summary.json` 的 `metrics.stage_b_training` 必须自动列出每个 seed
的 selected step、dev exact/private-probe/loss、tie-break 顺序、data-order
hash、trainable contract、optimizer contract、training-result hash 与 adapter
tree。训练 wall-clock 和 peak memory 只属于运行资源诊断，当前从外层
scheduler/runtime 日志人工回填，不参与科学 gate；缺失时必须写
`NOT_RECORDED`，不能编造数值。

| Seed | Selected step | Dev Exact | Tie-break evidence | Train wall-clock | Peak memory |
|---:|---:|---:|---|---:|---:|
| 2026072411 | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| 2026072412 | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| 2026072413 | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |

## 8. LoRA non-thinking final（基线固定 frozen-off）

### 8.1 Normal-RGB

| Checkpoint | Parse | Exact | Mapping | Response | Gain vs frozen-off |
|---|---:|---:|---:|---:|---:|
| Seed 1 | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Seed 2 | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Seed 3 | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Seed mean | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |

Seed range：`CHECK_REQUIRED`

至少两个 seed 提升：`CHECK_REQUIRED`

平均增益 ≥15pp：`CHECK_REQUIRED`

### 8.2 Controls

| Condition | Seed 1 | Seed 2 | Seed 3 | Seed mean |
|---|---:|---:|---:|---:|
| Oracle-symbolic | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Blank-image | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Final-frame-only | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Action-shuffle | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Cross-episode | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |

三 seed平均强负对照最大值（Blank/Final-only/Cross）：`CHECK_REQUIRED`

Normal margin ≥15pp：`CHECK_REQUIRED`

Action-shuffle 诊断：`CHECK_REQUIRED`

## 9. Private probes

| Checkpoint | Episode success，固定 128 分母；四个 probe 全对才记 1 |
|---|---:|
| Frozen thinking-off | `CHECK_REQUIRED` |
| Frozen thinking-on | `CHECK_REQUIRED` |
| Seed 1 | `CHECK_REQUIRED` |
| Seed 2 | `CHECK_REQUIRED` |
| Seed 3 | `CHECK_REQUIRED` |
| LoRA seed mean | `CHECK_REQUIRED` |
| Mean gain | `CHECK_REQUIRED` |

Mean gain ≥10pp：`CHECK_REQUIRED`

Parse failure 的 probe 处理已核查：`CHECK_REQUIRED`

## 10. Rule-use probe

本表只包含预注册的四个 non-thinking panel：frozen thinking-off 和三个
LoRA seed。Frozen thinking-on 不运行 Qwen rule-use；其预测规则的
fixed-executor private-probe 成绩已在第 9 节报告。

| Checkpoint | Oracle-rule | Predicted-rule | Wrong-one-field | No-rule |
|---|---:|---:|---:|---:|
| Frozen thinking-off | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Seed 1 | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Seed 2 | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Seed 3 | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |

Oracle-rule 是否优于 Wrong/No：`CHECK_REQUIRED`

显式规则是否影响 Qwen 自身预测：`CHECK_REQUIRED`

## 11. Paired bootstrap

```text
unit: scenario_group
groups: 32
replicates: 10000
seed: 2026072420
thinking statistic: Frozen-on group score - Frozen-off group score
LoRA statistic: three-seed-mean LoRA group score - Frozen-off group score
```

Mean difference：`CHECK_REQUIRED`

95% percentile interval：`[CHECK_REQUIRED, CHECK_REQUIRED]`

Lower bound > 0：`CHECK_REQUIRED`

## 12. 预注册 LoRA 判定

| 条件 | 结果 |
|---|---|
| ≥2 seeds improve | `CHECK_REQUIRED` |
| mean Exact gain ≥15pp | `CHECK_REQUIRED` |
| bootstrap lower >0 | `CHECK_REQUIRED` |
| Normal vs strong negative margin ≥15pp | `CHECK_REQUIRED` |
| control-margin paired bootstrap lower >0 | `CHECK_REQUIRED` |
| private-probe episode-success gain ≥10pp | `CHECK_REQUIRED` |

总体判定：`CHECK_REQUIRED`

## 13. 失败案例

按以下类别报告数量和代表性 episode ID：

| 类别 | 数量 | 代表 episode | 解释 |
|---|---:|---|---|
| JSON parse | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| mapping only wrong | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| response only wrong | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| both wrong | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| control shortcut | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| runtime/OOM/timeout | `CHECK_REQUIRED` | `CHECK_REQUIRED` | `CHECK_REQUIRED` |

不得只展示成功案例。

## 14. 结果分支与下一步

匹配分支：`A | B | C | D | E | F | INVALID`

证据：`CHECK_REQUIRED`

建议的唯一优先下一步：`CHECK_REQUIRED`

停止条件：`CHECK_REQUIRED`

## 15. 偏差和局限

环境偏差：`CHECK_REQUIRED`

科学协议偏差：`CHECK_REQUIRED`

缺失输出：`CHECK_REQUIRED`

主要局限：

- 四配置、合成 grid、已知规则族；
- 9B 单 checkpoint、固定 greedy hard-switch；未覆盖官方推荐 sampling 最优性能；
- 32 final groups；
- 三个训练 seed；
- 主 bootstrap 条件于这三个固定 seed；seed×group 两层区间仅为探索性；
- 最强负对照是观察三个预注册 control 的均值后选出，区间未重采样该选择步骤；
- private-probe 10pp 硬门是固定 128 episode 的点估计，没有独立确认性区间；
- rule-use subset 仅 16；
- 不包含 JEPA、开放程序、在线更新或 ARC-AGI-3 完整 agent。

## 16. 可复现 artifacts

| Artifact | Path | SHA-256 |
|---|---|---|
| protocol lock | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| environment lock | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| maximum-history compatibility report | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| preparation phase binding | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| signed scientific source records | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| model asset manifest | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| model asset revalidation evidence（compatibility/G3-G4/freeze/formal） | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Processor interface lock | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| LoRA target lock | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| dataset/split manifests | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| prompts/schemas | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| raw requests/responses | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| thinking reasoning/answer text and token IDs、closure/error metadata | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| Stage A completed-arm journals（审计专用） | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| parsed predictions | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| selected checkpoints manifest | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| adapters | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| LoRA BF16 trainable contracts | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| metrics/bootstrap | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| receipts/state snapshots | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| crash-recovery records（如有） | `CHECK_REQUIRED` | `CHECK_REQUIRED` |
| deviations/blocker archives/resolutions | `CHECK_REQUIRED` | `CHECK_REQUIRED` |

## 17. 结论边界确认

- [ ] 未声称解决 ARC-AGI-3
- [ ] 未声称 JEPA 有用/无用
- [ ] 未声称开放程序综合
- [ ] 未声称 EM/视频生成成立
- [ ] 未把 executor 成功等同于 Qwen rule-use
- [ ] 未把9B本协议负结果外推为官方 sampling、其他模型或整个方向失败
- [ ] 未把 LoRA 与 frozen thinking-on 或事后选择的 frozen 基线比较
- [ ] 未把 frames/probes/组内 episodes 当独立样本
