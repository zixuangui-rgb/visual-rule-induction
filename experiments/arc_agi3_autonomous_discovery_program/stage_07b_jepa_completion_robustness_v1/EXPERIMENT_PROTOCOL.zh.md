# SwitchDoor Stage 7B JEPA Completion Robustness v1：正式实验协议

协议 ID：`switchdoor-stage7b-jepa-completion-robustness-v1`

状态：**参考实验包完成前不得产生正式模型结论。** `config/experiment.json` 是条件、seed、
分母、统计和结果状态的唯一机器科学事实源。本文解释设计，不另设可在运行时修改的第二套数字。

## 1. 背景与唯一问题

Stage 7 的正式结果支持：冻结 V-JEPA 上的 `P0/V-cost/real-history guard` 能稳定降低
penalized primitive-action cost、减少 L2 cap，并保留正确/错误 typed rule 的方向性差异。
但完整 L2→L3 成功没有跨多个 confirmation lineage 分布。因此 Stage 7 是有效的部分阳性，
不能被解释为连续 JEPA controller 已经资格化。

本实验只问：

> 在冻结 V-JEPA、P0、typed oracle rule 与 Stage 7 guard 后，固定四头 scalar-cost
> aggregation、一次额外的 predicted-latent 前瞻，或二者的交互，能否把局部成本改善转化为
> fresh roots 上跨 base family、跨 mapping 的完整通关？

本实验保留正式四格，因此能够估计两个登记因素的主效应和交互。它不把 `mean4` 称为新的
“稳定训练法”：正结果最多证明这个有限四头聚合优于同一训练合同随机产生单头的期望控制。

## 2. 明确排除

本轮不加载 Qwen、LoRA、Reader、verifier 或 RuleBelief；不更新 V-JEPA、P0 或 auxiliary
P-cont；不搜索 loss、optimizer、ensemble size、guard、H3、beam width 或模型架构；不做
RL、联合训练或开放规则发现。J8 等历史接口包可以提供代码参考，但不能充当本实验的服务器结果。

Stage 7 已暴露 development/confirmation roots 只可用于实现测试和历史排除，不能用于选 K、
选 horizon、挑 head 或修改正式条件。没有 development selection：全部模型和算法先冻结，随后
一次性生成新 confirmation。

## 3. 固定模型与训练 roster

Stage 7 不能通过手填摘要继承。Stage 7B 必须读取实际 Stage 7 scientific config、freeze、formal
score、result capsule、confirmation execution source receipt、confirmation manifest、historical
exclusion union、selection lock 与由完整训练 receipts 重建的 checkpoint registry。Core 重新验证
Stage 7 result state、selected recipe、score/capsule/source receipt 交叉绑定，并由 registry 推导三条
base family；该过程在 model lock 前和最终 `formal-evaluate` 中各重放一次。

三条 Stage 7 confirmation base families 分别固定一份 P0、V2、existing V-cost `s0` 和
auxiliary P-cont/materialization producer。每个 base 再训练 `s1–s3` 三个 V-cost heads：

- warm start、架构、训练 population、real/P0/P-cont 三种 successor source、loss、optimizer、
  effective batch、update budget 与 final-update rule 完全继承 Stage 7；
- 新任务唯一改变的是事前登记的 V-cost order seed；
- 同一 base 的三个新 head 必须复用 `s0` 所绑定的同一个 auxiliary P-cont 与 materialization；
- 不得为每个 head 重训 P-cont，不得按表现重训、删除或替换 head；
- 九个新 first-final receipt 与三个继承 head 组成 model-roster lock。

在 model-roster lock 前，core 必须先从当前安装的 Stage 7B/7/6/5/4B/4、基础 SwitchDoor、three-level
environment 的 Python 文件与加载中的科学配置生成路径无关的 `core_source_manifest`。当前实现绑定
这些登记 package 下的全部 Python/config 字节，不绑定文档、缓存、绝对路径、GPU 型号或框架 patch
版本。`source_revision` 由
manifest 内容自动派生，不能由执行者手填。Model lock 必须绑定该 manifest；roots 通过 model lock
间接绑定同一 source identity。Manifest 发布后若任一受保护字节变化，旧 model lock/roots 不再有效。

只有完整 model-roster lock 发布后，fresh-root generator 才获得执行授权。模型表现差、某个 seed
较弱或 ensemble 不提升均不是省略正式条件的理由。

## 4. 两个因素

### 4.1 `readout_aggregation`

`single`：四个 head 分别控制独立 engine clone；root 内最终平均四条轨迹，估计从当前训练合同
得到一个随机 single head 的有限-roster 期望表现。

`mean4`：同一 base 的四个 head 对**同一个 predicted node**各自产生 calibrated scalar cost，
先取等权算术平均，再做任何 depth minimization。禁止 latent averaging、动作投票、learned weight、
member-wise argmin 后平均或丢弃非有限成员。任一必需 member/node 输出失败时，整个 decision 使用
登记的 action-0 fallback 并保留在分母。

### 4.2 `planning_horizon`

H1 对每个首动作计算：

```text
S1(a1) = 1 + Vbar(P0(z, a1, rule), rule)
```

`depth_le_2` 还穷举五个第二动作：

```text
z1 = P0(z, a1, rule)
z2 = P0(z1, a2, rule)
Q(a1) = min(1 + Vbar(z1, rule), min_a2(2 + Vbar(z2, rule)))
```

每个 decision 固定评估 5 个 depth-1 nodes 与 25 个 depth-2 nodes，不 pruning。tie tuple 为
`(score, first_action_index, depth, second_action_index)`。Guard 只根据真实历史作用于首动作：屏蔽
某个 `a1` 等价于屏蔽以它开头的所有候选；imagined `a2` 不读取 guard 或 RGB history。

Predicted `z1/z2` 只存在于当前 planner scratch space。系统只执行选中的 `a1`，读取新真实 RGB，
重新编码并重新规划；predicted latent 永远不能写入事实、observation history 或 belief。

H1 与 depth≤2 不等计算：后者每步使用 30 而非 5 个 predictor nodes；mean4 又使 readout nodes
乘四。正式结果必须同时报告调用量和 wall time，不能声明 equal-compute superiority。

## 5. Fresh population 与非对称正式 roster

历史 exclusion union 必须逐项包含 Stage 7 的完整历史 union，以及服务器内 Stage 7 fresh
confirmation 的 64 个 L2 与 64 个 L3 orbits。新 generator 只在 model lock 后物化 128 个
canonical L2→L3 roots；不同 composite roots 不共享 L2 或 L3 orbit，每关八个 D4 transform
各出现 16 次。

每个 `root × mapping twin × base family` 是一个 complete randomized block，其中有 11 行：

- 四个 `single_h1_true` heads；
- 一个 `mean4_h1_true` ensemble；
- 四个 `single_d2_true` heads；
- 一个 `mean4_d2_true` ensemble；
- 一个 checkpoint-identical `mean4_d2_wrong` ensemble。

因此正式 roster 是 768 个十一行 blocks、8448 episode rows。它不是五臂普通笛卡尔积。
每个 block 内按冻结 seed 随机执行顺序，每行使用独立 environment clone、相同初态、cap 与 scorer。
唯一独立 `n` 是 128 roots；mapping、base、head、level、decision 和 episode 都是 root 内重复测量。

Wrong rule 是 evaluator true typed rule 的确定性 complement，并同时输入 P0 和全部 V-cost heads。
True/wrong 必须共享同一四头 stack、planner 和 guard；它不是 Reader error 模拟。

## 6. First-final 执行与 exact replay

任何正式模型调用前，create-once SQLite ledger 必须原子写入全部 8448 个 `CLAIMED`。每个 formal
key 只能通过唯一 wrapper 执行：先在事务中持久化 `ACQUIRED` 与唯一 lease，再调用一次 runner，最后
把第一份 raw trace、finalization receipt、`FINALIZED` event 和状态原子封存。同一 block 的 acquisition
必须严格遵循冻结的 `order_within_block=0..10`；不同 block 可交错。最终 snapshot 必须独立重放
8448 条 `CLAIMED`、8448 条 `ACQUIRED` 和 8448 条 `FINALIZED`，并与 claims、traces、receipts 的
完整 census 和 digest 一致。

当前协议没有 step-level durable trace journal，因此 acquisition 后的崩溃、进程丢失或 runner 异常
不可安全恢复：重新计算可能选择性替换第一次模型结果。此时本轮固定分母不能完成，应返回
`SERVER_EXECUTION_INTERRUPTED` invalid capsule；不得发放第二个 lease、覆盖 ledger 或重算该行。

全部 8448 行封存并导出后，正常结果只能通过一次 `formal-evaluate` 产生。该入口先校验 source
manifest/model lock，再让 runtime adapter 在一次性子进程中把模型转换为临时 tensor/path data
bundle；adapter 的 module、class、forward、hook 和全局状态不得进入 formal core。Formal core 用登记
factory 重建模型后，在同一进程和同一内存链中依次完成 exact audit、score、private diagnostic、formal
run receipt 与 result capsule。各阶段先写同父目录临时目录，全部成功并在结束时再次校验 source、model
lock 和临时 materialization 后，才原子发布一个 create-once 正常结果目录。主链失败不得留下可见的
部分正常 score/capsule。

每个 decision receipt 保存：

- 当前真实 latent identity；
- 5/30 个 predicted-node identities；
- 每个 node 的逐-member cost 和先平均后的 cost；
- depth 比较、首动作 ranking、guard decision、执行动作；
- predictor/readout node 与 batch-call counts；
- fallback 和模型输出失败状态。

Formal core 不接收 environment adapter。它从 root manifest 内的 materialized boards 用 core physics
构造新 engine clone，重放 L2、关间 reset 与 L3，并验证每一步 RGB、终止、cap、guard history、cost
和 completed levels；模型/runner 自报 summary 不进入正式分数。Runtime adapter 子进程只读取实际
V-JEPA/P0/V-cost modules 并输出 CPU tensor state、checkpoint/source 路径、文件 digest 与登记的目标
`formal_core_device`。Core 把这些视为不可信数据：先验证 V-JEPA checkpoint bytes、登记 Git commit、
实际 `state_dict`/schema 与 source；再从登记 source root 调用冻结的
`vit_base(**model_factory_kwargs)` 并 strict-load checkpoint。P0 与 12 个 V-cost heads 也只提取已验
state，分别 strict-load 到 `build_pcont`/`build_vcost` 构造的 canonical module。Runtime module 的
非参数配置、forward hook 或 instance override 不参与正式计算；canonical state 与非参数架构 identity
在完整重放前后必须相同。临时 tensor bundle 在正常目录发布前删除。

只有真正的模型**输出值**失败进入固定分母：V-JEPA 返回非 Tensor、错误 shape、非浮点或 non-finite，
以及 P0/V-cost 返回缺失、错误 shape、非浮点或 non-finite 时，decision 使用 action 0 fallback。Checkpoint、
source、state、schema 或接口身份错误，trace/receipt 格式错误，RGB/transition/replay 错误和分母不完整
均 fail closed；OOM 或模型运行时异常是基础设施中断，不能伪装为 action-0 模型输出失败。

## 7. Endpoint 与统计

唯一主 endpoint 是完整两关 episode completion。每个 root 先形成四个 true-rule cell：

```text
C00 = single/H1，平均 2 mappings × 3 bases × 4 heads
C10 = mean4/H1，平均 2 mappings × 3 bases
C01 = single/depth≤2，平均 2 mappings × 3 bases × 4 heads
C11 = mean4/depth≤2，平均 2 mappings × 3 bases
```

唯一主要比较是 `mean(C11 - C00)`。Aggregation、horizon 和 interaction 分别使用完整
`2×2` root-level contrast。所有 contrast 共用同一组 root bootstrap indices；10,000 次配对
percentile bootstrap。Primary、cost、rule 为 95% CI；三个因素量使用 Bonferroni 98.333% CI。

次指标包括 completed levels、penalized cost、L2/L3 cap、self-loop、short-cycle、guard、模型失败、
计算量，以及匿名 12 个 single-head cells 的 dispersion。Cost 正方向定义为 `C00 - C11`；规则
completion 正方向定义为 `C11_true - C11_wrong`。

Qualification 同时要求：固定分母与执行合同有效；primary completion、cost saving、true-rule
completion 相对 wrong-rule completion 三个 contrast 的 **estimate 与 95% CI 下界都严格大于零**；
六个 base×mapping cells 每格至少两个不同成功 roots。这些是结果分类规则，不是提前停止条件。

正式 result state 与 factor attribution 分开。Primary CI 下界不为正时，state 只写
`VALID_COMBINED_COMPLETION_GAIN_UNCONFIRMED`，不把非正点估计误写为“已证明无增益”。规则 contrast
未通过时写 `VALID_DISTRIBUTED_COST_GAIN_RULE_SENSITIVITY_UNCONFIRMED`，不写“rule insensitive”。只有 primary 已确认时，
attribution 才分别给出 aggregation main effect、horizon main effect 与 interaction 的
`positive_supported` 三个独立布尔值；`false` 只表示本实验未确认正效应，不表示机制不存在。

## 8. Scorer-private 诊断

8448 个 first-final traces 全部完成、formal core 在内存中产生 score 后，`formal-evaluate` 才对
`mean4_d2_true` 实际访问的所有真实 decision 做一次 scorer-private census。诊断不能回传给
controller，不能改变 model、threshold、结果状态或是否继续运行，也不存在独立正式 `diagnose`
入口。

`COMPLETE` 诊断只能由包内 core producer 从 bound roots、raw action prefix、core physics 与锁定模型
重算，服务器不得自填 diagnostic rows。对每个真实 visited state 和动作 `a`：

```text
Exact(a) = 1 + BFS-shortest-remaining(core_step(s,a)); terminal remaining = 0
True-H1(a) = 1 + mean4 V(encode(core_step(s,a)))
Pred-H1(a) = 1 + mean4 V(P0(z,a))
Teacher-D2(a1) = min(True-H1(a1), min_a2 2 + mean4 V(encode(exact_second_successor)))
Recursive-D2(a1) = min(Pred-H1(a1), min_a2 2 + mean4 V(P0(P0(z,a1),a2)))
```

Terminal state 对第二步保持吸收；因此 `+2` 候选存在，但 H1 的 `+1` 候选可以胜出。Latent drift 是
25 个 `(a1,a2)` 节点各自 `predicted z2 - exact encoded z2` 的 RMS，再对节点取均值。Scorer 比较
true/predicted successor 与 teacher/recursive depth-2 的 exact action regret，并记录 guard 是否屏蔽
全部 exact-optimal 首动作。先在 decision 内计算，再在 root 内平均，最后只对 128 roots 推断。

任一诊断模型输出失败使 summary 为 `INCOMPLETE/MODEL_OUTPUT_FAILURE`；诊断基础设施失败产生
`INCOMPLETE/DIAGNOSTIC_INFRASTRUCTURE_FAILURE`，且不发布 private diagnostic rows/runner receipt。
它们不抹掉已经有效的主实验，但禁止声称瓶颈归因完成。本正式入口不提供“主动不运行诊断”分支。

## 9. 有效性、结论边界与服务器回传

以下情况 fail closed：Stage 7 实际结果证据不能重建；core source manifest 不能由当前字节重放、由
执行者手填 revision，或 manifest 发布后受保护源码发生漂移；Stage 7 fresh roots 未加入 exclusion；root 在
model lock 前物化；按表现挑/删/重训 head；新 head 使用不同 P-cont/materialization；四格改变 P0、
training recipe、guard、cap 或 rule；true/wrong stack 不同；private successor 或 exact state 进入
planner；predicted latent 进入真实历史；claim 未在模型调用前 acquisition；同一 key 重算或覆盖；缺失
episode 被移出分母；planner receipt 或 raw action 无法 exact replay；把 8448 rows 当独立 n。

低分、无提升、CI 跨零、某 seed 弱、wrong rule 不降、诊断显示 predictor/readout 失败均为有效结果，
必须完整报告。

Normal score、diagnostic 与 capsule 必须来自同一次 `formal-evaluate` 原子包。独立
`validate-score`、`validate-diagnostic`、`validate-capsule` 只检查结构、digest 和包内交叉绑定，不能把
外部构造的文件赋予正式 producer 身份。服务器只回传 `RESULT_CAPSULE.zh.md` 允许的 aggregate
`result_capsule.json`。Capsule 可包含 schema 固定的 bounded `formal_run_receipt` 及其 digest；除此之外
不回传 core source manifest、独立 formal run receipt 文件、roots、RGB、actions、latents、trajectories、
checkpoint、bootstrap draws 或服务器绝对路径。正结果只适用于登记的三条 base、四头
聚合、额外 depth≤2 计算、oracle typed rule 与合成 SwitchDoor fresh roots；不证明 LLM、开放规则、
equal-compute 优势、通用稳定训练、通用世界模型或 ARC-AGI-3 能力。
