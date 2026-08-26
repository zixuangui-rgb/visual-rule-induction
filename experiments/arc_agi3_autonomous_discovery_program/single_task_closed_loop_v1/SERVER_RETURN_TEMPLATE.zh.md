# SINGLE_TASK_CLOSED_LOOP_SERVER_RETURN

> 本文件是填写模板，不包含任何实验结果。删除所有 `<填写：...>` 提示后再正式回传；不要
> 用示例数值替代缺失结果。

## 1. 总状态

- 返回状态：`<填写：VALID / CONTRACT_INVALID / INFRASTRUCTURE_INCOMPLETE>`
- 代码版本：`<填写：commit 或等价源码身份>`
- 科学配置身份：`<填写：experiment.json 的 SHA-256>`
- 正式数据身份：`<填写：canonical-topology-v2 数据 ID 与摘要>`
- confirmation 是否仅运行一次：`<填写：是/否，并给运行 ID>`
- 是否存在正式模型结果：`<填写：是/否>`

## 2. 实际实现与身份绑定

### 协议 A

- reader 基座与 processor：`<填写>`
- LoRA recipe 与三个 checkpoint：`<填写>`
- prompt / schema 身份：`<填写>`
- fact ledger、verifier、compiler、exact dynamics、planner 身份：`<填写>`

### 协议 B

- frozen public RGB parser 与最小 effect features：`<填写>`
- tiny effect predictor 架构与参数量：`<填写>`
- rule-conditioned / rule-blind 三 seed checkpoint：`<填写>`
- effect schema、exact-next 与 semantic-table 实现身份：`<填写；B 不运行 planner>`
- public-RGB→effect-feature projection API 身份：`<填写；说明 train-b census 本身不跑 RGB pipeline>`

## 3. 环境、工程适配与事件

- 硬件与软件环境：`<填写>`
- 实际路径、并行和 batch：`<填写>`
- engineering adaptations：`<填写；无则明确写 NONE>`
- protocol deviations：`<填写；无则明确写 NONE>`
- incidents、timeout 与原样重试：`<填写；无则明确写 NONE>`

## 4. 有效性检查

| 检查 | 状态 | 证据路径/摘要 |
|---|---|---|
| canonical topology 唯一且不是 D4 重复 | `<填写>` | `<填写>` |
| root/D4/twin 及其派生 history/transition 实例 split 隔离 | `<填写>` | `<填写>` |
| Reader 10 个 prompt（1/1/4/4）/ 4 个 History pairs census 与跨 split 完全重合边界 | `<填写>` | `<填写>` |
| 正式 A Reader calls 仅 L1、9 个 train-set 签名、每 learned cell 2 calls | `<填写>` | `<填写>` |
| 所有 A rows 的 L1 首个 informative probe 均为红开关 | `<填写>` | `<填写>` |
| same/cross 首个真实反馈前一致 | `<填写>` | `<填写>` |
| public/private/future 防火墙 | `<填写>` | `<填写>` |
| prediction 不污染 ledger/belief | `<填写>` | `<填写>` |
| arms checkpoint/预算/scorer 匹配 | `<填写>` | `<填写>` |
| confirmation 未参与选择 | `<填写>` | `<填写>` |
| 固定分母闭合 | `<填写>` | `<填写>` |
| row→root/arm/seed/input/checkpoint/trace 可追溯 | `<填写>` | `<填写>` |

若任何科学有效性检查失败，应把总状态标为 `CONTRACT_INVALID`，并把性能数值放在“不可解释的
观测”而不是正式结论中。

## 5. 数据与分母

| Split/协议 | 注册单位 | 实际单位 | 注册请求/rows | 成功/接受 | 无效/拒绝 | 非法/缺失动作 | 超时 | episode 失败 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train A Reader examples | `<填写：128 roots>` | `<填写>` | `<填写：512 supervised rows>` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` |
| Dev A | `<填写>` | `<填写>` | `<填写>` | `<填写>` | `<填写>` | `<填写>` | `<填写>` | `<填写>` |
| Confirmation A | `<填写>` | `<填写>` | `<填写>` | `<填写>` | `<填写>` | `<填写>` | `<填写>` | `<填写>` |
| B 完整有限语义表 | `<填写：cell>` | `<填写：cell>` | `<填写>` | `<填写>` | `<填写>` | `N/A` | `N/A（本地 MLP 无 query timeout）` | `N/A` |

分母闭合说明：`<填写：逐项说明注册请求如何等于所有结果类别之和>`

deterministic parser/planner 无法重放的停止不得填入性能 rows；应登记为 infrastructure incident，
在同一 freeze 下原样补齐对应 cell 后再闭合分母。

## 6. 协议 A 正式结果

### 主结果

| Arm | root-level cost | root-first 95% CI | 三关完成率 | 无效/拒绝输出率 | 超时率 |
|---|---:|---:|---:|---:|---:|
| Full Carry | `<填写>` | `<填写>` | `<填写>` | `<填写>` | `<填写>` |
| Level Reset | `<填写>` | `<填写>` | `<填写>` | `<填写>` | `<填写>` |
| Oracle Rule | `<填写>` | `<填写>` | `<填写>` | `N/A（无 Reader）` | `N/A（无 Reader）` |

- `Level Reset - Full Carry` 配对差：`<填写：估计值、95% root-first CI>`
- 三 seed 分别结果与范围：`<填写>`

### 机制结果

| 指标 | 固定分母 | 结果 | 采样区间/说明 |
|---|---:|---:|---|
| informative-prefix rule exact | `<填写：8 unique prompts/seed>` | `<填写：逐 seed exact>` | `N/A（训练见过 prompt 的有限 census）` |
| pre-evidence UNKNOWN exact | `<填写：1 unique prompt/seed>` | `<填写：逐 seed exact>` | `N/A（有限 census）` |
| no-op UNKNOWN exact | `<填写：1 unique prompt/seed>` | `<填写：逐 seed exact>` | `N/A（有限 census）` |
| History Swap aligned belief flip | `<填写：4 unique pairs/seed>` | `<填写：逐 seed exact>` | `N/A（有限 census；正式判据要求每 seed 4/4）` |
| Typed Rule Flip aligned door-effect flip | `<填写：全部注册确定性 queries>` | `<填写>` | `N/A（确定性 census）` |
| Typed Rule Flip first-functional-switch flip | `<填写：全部注册确定性 queries>` | `<填写>` | `N/A（确定性 census）` |
| rejected-proposal 后恢复 | `<填写：eligible episodes→roots>` | `<填写>` | `<填写：root-first 95% CI>` |

完成率、无效/拒绝输出率、超时率和 rejected-proposal 恢复率必须先在 episode 内聚合技术
query，再在 canonical root 内等权平均 seed 与 twin，最后对 root 均值 bootstrap；另外报告 raw
technical numerator/denominator，但不得让 call 多的 episode 获得更高权重。Reader prefix/History
Swap 只按 10 个唯一 prompt 与 4 个唯一 pair 做逐 seed exact census；三 split 签名完全重合，
不得声称 held-out Reader 泛化，也不得为这些 census 报 root CI。

## 7. 协议 B 正式结果

### 主结果

| Arm | 完整 120-cell effect exact | 采样区间 | 参数量 | invalid rate |
|---|---:|---:|---:|---:|
| Rule-conditioned | `<填写：三个 seed 分别值>` | `N/A（有限总体 census）` | `<填写>` | `<填写>` |
| Rule-blind | `<填写：三个 seed 分别值>` | `N/A（有限总体 census）` | `<填写>` | `<填写>` |
| Exact-next | `<填写>` | `N/A（有限总体 census）` | `0` | `<填写>` |

- `Rule-conditioned - Rule-blind` 完整有限表差：`<填写：三个 seed；不得报告 root-first CI>`
- 三 seed 分别结果与范围：`<填写>`

### 机制结果

| 指标 | 固定分母 | 结果 | 采样区间/说明 |
|---|---:|---:|---|
| typed-rule flip aligned effect flip | `<填写：6 sensitive pairs/seed>` | `<填写>` | `N/A（有限 census）` |
| 全部 rule-insensitive pairs consistency | `<填写：54 pair/seed>` | `<填写>` | `N/A（有限 census）` |
| conditioned / blind 参数量相等 | `<填写>` | `<填写>` | `N/A（确定性身份检查）` |
| exact-next 全表 exact | `<填写：120 cell>` | `<填写>` | `N/A（确定性 census）` |

## 8. 可复核 trace 与失败类型

- 预注册方式抽取的成功 trace：`<填写：至少一个路径>`
- 预注册方式抽取的失败 trace：`<填写：至少一个路径；若无失败则说明>`
- History Swap / Typed Rule Flip 配对 trace：`<填写：路径>`
- 主要失败类型及 root 数：`<填写>`
- 不可解释或反例：`<填写>`

不得只挑选美观的成功案例。trace 摘要必须区分真实观察、模型输出、scorer 结果和研究解释。

## 9. 结果解释

### 观察到什么

`<填写：只陈述正式数值与方向>`

### 支持什么

`<填写：严格按协议 A/B 的结论边界>`

### 不支持什么

`<填写：至少覆盖联合 learned 闭环、JEPA 必要性、开放机制发现和 ARC-AGI-3 外推>`

### 下一步

`<填写：依据预注册结果模式给建议；不要把开发集选择写成 confirmation 证据>`

## 10. 原始工件登记

| 工件 | 路径 | 行数/大小 | 身份摘要 |
|---|---|---:|---|
| 数据 manifest | `<填写>` | `<填写>` | `<填写>` |
| split/root identities | `<填写>` | `<填写>` | `<填写>` |
| A 原始 rows/traces | `<填写>` | `<填写>` | `<填写>` |
| B 原始 rows/queries | `<填写>` | `<填写>` | `<填写>` |
| checkpoints | `<填写>` | `<填写>` | `<填写>` |
| logs/incidents | `<填写>` | `<填写>` | `<填写>` |

## 11. 机器可读摘要

下面 JSON 必须与正文同源；不得手工填写另一套数字。

```json
{
  "status": "<填写>",
  "protocol_family_id": "switchdoor-single-task-closed-loop-v1",
  "config_sha256": "<填写>",
  "confirmation_run_id": "<填写>",
  "validity": "<填写>",
  "protocol_a": {
    "primary_contrast_estimate": "<填写>",
    "primary_ci95": "<填写>",
    "reader_scope": "FINITE_TRAIN_SEEN_PROMPT_CENSUS_NOT_HELD_OUT_GENERALIZATION",
    "history_swap_exact_by_seed": "<填写：每 seed 4 pair>",
    "mechanism_status": "<填写>"
  },
  "protocol_b": {
    "primary_contrast_estimate": "<填写>",
    "primary_ci95": "N/A_FINITE_CENSUS",
    "mechanism_status": "<填写>"
  },
  "raw_artifact_root": "<填写>"
}
```
