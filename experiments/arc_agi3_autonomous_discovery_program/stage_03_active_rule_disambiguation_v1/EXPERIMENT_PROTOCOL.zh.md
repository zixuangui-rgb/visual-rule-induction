# SwitchDoor Stage 3 Active Rule Disambiguation v1：正式实验协议

状态：**设计冻结，尚无正式模型结果。**

协议 ID：`switchdoor-stage3-active-rule-disambiguation-v1`

`config/experiment.json` 是唯一机器科学事实源。本文只解释配置；若二者不一致，必须停止并修正，不能
绕过配置运行。

## 1. 唯一研究问题

Protocol C 已说明冻结 Reader belief 与冻结 conditioned predictor 可以组合并降低跨关成本，但其 L1
证据一次即决定规则，没有检验不确定时的主动消歧和错误承诺后的恢复。本阶段只问：

> 在登记的低成本诊断、高成本执行 challenge 中，保留两个 typed-rule hypotheses、主动取得一次真实
> 区分反馈的完整 controller，是否比先硬提交一条规则、只在真实任务反馈矛盾后纠正的 controller
> 降低完整 episode 动作成本？

这是系统级 treatment：set-valued belief、双假设 predictor query 和主动 probe 一起变化。实验不能把
结果单独归因于某一个组件，也不检验通用或最优 value-of-information 算法。

## 2. 只保留两个 arms

### 2.1 `active_multi_belief`

初始 factual belief 是 `{SAME_COLOR, CROSS_COLOR}`。agent 沿公开最短路线经过 diagnostic 红开关时，
把同一个公开 RGB state、同一个 `INTERACT` 分别与两个候选 typed rule 送入同 seed 的 frozen
conditioned predictor。只有两个合法预测 effect 不同时，才付一次真实 `INTERACT`。

预测分支只能决定是否探测，不能写入 factual ledger 或 belief。真实执行后的 RGB 前后差异经独立
verifier 形成 factual event；只有该事件可以把 belief 收缩为 singleton。随后 belief 保留进入两个执行关。

### 2.2 `reactive_single_commit`

该臂保留相同的两规则 catalog，但行动规划只使用一个事前分配的 singleton commit，并跳过可选 probe。
commit 不是固定颜色：在每个 predictor seed 内，32 roots 上精确平衡 16 个 `SAME_COLOR` 和 16 个
`CROSS_COLOR`；同一 root×seed 的两个 mapping twins 共享 commit，因此恰好一次正确、一次错误。

若 L2 的真实开门效果与 commit 矛盾，verifier 立即纠正并重新规划；纠正后的 belief 必须保留到 L3。
L3 用于验证恢复结果能被继续使用，不把 belief 再次重置来夸大效应。

### 2.3 两臂共享项

两臂使用同一物理环境、root/D4、mapping twin、checkpoint、public RGB parser、移动 router、factual
verifier、predictor-backed BFS、fallback、action cap、候选动作和 scorer。每个真实 step 后重新解析
RGB 并规划。两臂不能共享另一臂获得的事实。

## 3. Population 与结构 assay

从 canonical-topology-v2 的公开组合流中，在 A/B 的 288 roots 与 Protocol C 的 64 roots 之后扫描，
固定选择最先出现的 32 个、其 canonical `L2+L3` pair 从未被先前位置使用的 candidates。配置直接登记
32 个 source positions。旧 source root ID 只作 lineage；实际 Stage 3 root ID 由
`new diagnostic + old L2 + old L3` 的完整 D4 orbit 重新计算。

每个 formal root 在任何模型调用前整体通过以下 model-free 检查，不得失败后跳过或替换：

- 32 个 source roots、execution pairs 和 Stage 3 composite root IDs 各自唯一；
- 与先前 root/orbit 零重叠；
- diagnostic 可不交互直接完成，probe 恰好多一个 primitive action；
- probe 的真实 SAME/CROSS effects 可区分；
- L2/L3 在两种 mapping 下可解，twins 初始 RGB 相同；
- SAME-first 与 CROSS-first 在 mapping twins 上标签对称；
- exact reference 的登记系统差为 1.5 actions；该项只检验 manipulation 构造，不是模型结果；
- 三个 level 的 D4 transforms 在 32 roots 上各变换恰好 4 次。

不按 active learned outcome、模型置信度或效应大小筛选/替换 root。

## 4. 独立单位、随机化与固定分母

独立统计单位只有 32 个 Stage 3 canonical composite roots。mapping twins、predictor seeds、arms、三个
levels、planner expansions 和 predictor requests 全部嵌套在 root 内，不增加统计 `n`。

固定分母：

- `32 roots × 2 mappings × 3 seeds = 192` paired run blocks；
- `192 × 2 arms = 384` trajectory rows；
- `384 × 3 levels = 1152` level rows。

运行按 seed 0、1、2 分批；每批 block 顺序固定 seed 随机化。每个 seed 内两臂各恰好 32 次先执行。
commit、block order、arm order、D4 和 bootstrap 使用分离的登记 seeds。

## 5. 指标与事前判据

每个 level 完成时计实际 primitive actions；未完成或未进入时计该 root-level 的冻结 action cap。cap 为
private oracle shortest length 的三倍，只能用于资格化、预算和评分，不能进入 controller。

主指标：

```text
episode_penalized_total_actions
  = diagnostic + execution_1 + execution_2 的 completed/penalized actions 总和
```

次指标是该总数除以三个 private oracle lengths 之和。唯一主差：

```text
reactive_single_commit - active_multi_belief
```

评分顺序固定为 trajectory → root/arm 内平均两 mappings 与三 seeds → root 内 paired difference → 只
bootstrap 32 roots。使用 two-sided 95% paired percentile bootstrap，10,000 draws。

只有完整固定分母结束后，同时满足以下条件才支持登记主张：

1. 主差 CI 下界高于 0；
2. 每条 active row 都出现“双假设预测分歧 → 真实 informative probe → factual singleton”；
3. 每条错误 reactive commitment 都因真实反馈得到纠正。

该规则只解释结果，不是提前停止门。CI 上界不高于 0 记有效负结果；CI 跨 0 记有效不确定结果；CI
为正但机制条件不完整，不支持登记机制主张。

mapping、initial commit 和 model seed 是完整预注册诊断，不是额外主假设。

## 6. 失败语义和信息防火墙

predictor 非法输出或 no-plan、public fallback、action cap 和 episode failure 均保留在固定分母。模型
runtime exception、OOM、进程中断或缺失 block 属基础设施未完成，不能伪造成 penalty row；可在相同
binding 下补齐缺失的确定性 block，不能覆盖已有 block 或只重跑低分 cell。

- true mapping 只进入 environment 与 scorer；
- controller 只接收 public RGB parse、factual events、candidate rule 和 candidate action；
- exact solver 只用于资格化、cap 和 score；
- 两个预测分支必须从同一个 public state 出发；
- predicted successor 与 factual successor 类型和字段分离；
- belief 只能由真实 RGB transition 更新；
- optimizer updates 必须为 0，checkpoint 在 freeze/run/score 间不变。

CUDA、依赖、路径、缓存、GPU 拓扑和调度方式允许服务器适配并记录，只要不改变上述科学合同。

## 7. Freeze、正式运行和有限回传

第一次 formal predictor call 前，freeze 必须绑定：科学 config/implementation、root manifest、schedule、
事前 `run_nonce`、Experiment B manifest、840-row raw finite census 和三个 conditioned checkpoint SHA。
三个 checkpoint 必须是 seed 对应、rule-conditioned、完整 120-cell exact 的冻结模型。

每个 block 原子保存两条 arm rows；已有 block 只能深度重放，不能覆盖。score 必须从所有 384 raw
trajectories 重放真实物理、模型请求、belief 更新、固定分母和 root-first 分析，然后生成唯一 capsule。

服务器数据限制下，raw rows、RGB、逐动作 trace、模型文件和日志永久留服务器。只回传完整 canonical
`stage3_decision_capsule.json` 和 SHA-256。capsule 是服务器内部 scorer 的绑定摘要，不是本地 raw-data
复现。

## 8. 允许的结论

正结果最多支持：在登记的、确定性、完全可见、closed two-rule、低成本诊断/高成本执行 SwitchDoor
challenge 中，冻结 predictor 支持的 multi-candidate controller 可以通过一次真实 probe 提前消歧，
并相对平衡 single-rule commitment＋真实矛盾后纠正的 controller 降低完整 episode 动作成本。

不支持单组件因果归因、最优 VOI、Reader/LLM 假设生成、开放规则发现、噪声或部分可辨识证据、未见
规则语义、JEPA 必要性、一般 ARC-AGI-3 能力或一般世界模型结论。
