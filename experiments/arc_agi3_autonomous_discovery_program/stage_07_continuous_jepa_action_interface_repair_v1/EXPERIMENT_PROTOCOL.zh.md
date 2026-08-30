# SwitchDoor Stage 7 Continuous JEPA Action Interface Repair v1：正式实验协议

协议 ID：`switchdoor-stage7-continuous-jepa-action-interface-repair-v1`

状态：**设计冻结；正式服务器结果尚未产生。** 本机测试、model-free audit、exact solver 检查和合成
smoke run 都不是模型实验结果。

`config/experiment.json` 是 population、seed、lineage、recipe、分母、选择顺序、统计方法和结果状态的
唯一机器科学事实源。本文只解释为什么这样设计以及结果能支持什么；两者若不一致，必须在首次正式模型
调用前修正并重新冻结，不能在运行时绕过配置。

## 1. 背景与唯一研究问题

Stage 6 的服务器 scorer 给出了执行有效的负结果：Reader/verifier 接受的规则大多正确，但 online update
相对 blocked update 没有稳定降低连续 episode cost，而且包括 true-rule oracle arm 在内的大多数轨迹在
L2 达到 action cap。Stage 6 因而没有证明 belief correction 无价值；它只表明当前连续动作接口无法稳定
把正确规则转成完成任务的动作。

本阶段只问：

> 在 typed rule 已由 evaluator 直接给定、完全移除 Reader 与 belief update 后，连续状态训练的 predictor、
> 统一尺度的 cost-to-go readout 和只读取真实历史的 loop guard，能否修复冻结 V-JEPA 上的一步连续动作
> 接口，并在全新 L2→L3 roots 上相对 concurrent P0/V2/stateless baseline 降低惩罚动作成本？

这是“寻找并确认一个可用 repair recipe”的实验，不是三个因素各自的最终因果归因实验。完整析因开发集
用于分离明显的主效应与交互，但最终正式声明只属于 selection lock 指定的整体 pipeline。

## 2. 本轮明确排除的内容

本实验不加载 Qwen、LoRA 或任何 LLM，不运行 Reader、parser、verifier、RuleBelief 或 diagnostic probe。
它不训练 V-JEPA encoder，不做多步 predicted-latent rollout、强化学习、联合端到端训练或开放规则发现。

Stage 6 的 raw trajectories 只允许在服务器内部做一次事前有限诊断，并提供开发 root/排除边界；它们
不能进入 confirmation score，也不能据此修改已冻结的 factor grid、选择规则或确认 population。

## 3. 统一的连续动作接口

Development 八格与 confirmation 三臂都使用同一接口：在 L2 和 L3 的**每个非终止真实状态**，从最新
真实 RGB 重新编码冻结 V-JEPA latent，对登记的五个 primitive actions 各做一次独立一步预测，经相应
readout 排序，再由相应 controller 选择一个真实动作。执行后读取新 RGB，并从真实状态重新开始下一轮。

```text
current real RGB
→ frozen V-JEPA encoder
→ five independent (latent, action, typed rule) one-step predictions
→ one scalar readout per predicted successor
→ optional real-history guard
→ exactly one real primitive action
→ next real RGB
→ re-encode and replan
```

本阶段不使用 Stage 6 的 public-geometry router。`baseline_true_rule` 是 P0/V2/stateless 在上述统一 Stage 7
接口上的 concurrent baseline，不是对 Stage 6 composite controller 分数的复述。

Predictor prediction 不能写入 observation/history，不能递归作为下一步 latent。所有 learned inference
输入严格限于当前真实 RGB latent、候选 action 和直接提供的 typed rule；exact state、gold action、hidden
mapping、future observation 和 oracle distance 均禁止进入推理接口。Exact solver 只可离线生成训练标签、
固定 cap、验证可解性和评分。

Episode 连续执行 L2→登记的关间 reset→L3。即使 L2 达到 cap，也仍计入 L2 cap penalty、清空 guard
history，并从登记初态执行 L3；不得把 L3 记为未到达。主 endpoint 是两关的
`episode_penalized_primitive_action_cost`：完成关计实际执行的 primitive-action 数，未完成关计该关
`3 × evaluator-private oracle shortest length`，episode cost 为 L2 与 L3 两项之和。Guard history 以 level
为作用域，关间清空，避免把不同 topology 的相同 RGB hash 当成同一状态。

每条 episode row 显式保存 `l2_action_cap_hit` 与 `l3_action_cap_hit`，不得从自由文本推断；完整性检查要求
`completed_levels == int(not l2_cap) + int(not l3_cap)`。L2 cap reduction 进入 qualification，L3 cap 只作
预注册诊断，不能替换主比较。

但这些 episode aggregate 本身不作为可信评分来源。每个 formal key 必须在首次模型调用前持久化 claim，
且只能有一个 first-final raw step artifact；恢复只能复用它。Development 与 confirmation 都由 scorer 在
独立 engine clone 上对 raw actions 逐步调用 exact environment，重算 RGB transition、终止、cap、两关 cost
及所有计数。模型/执行器自报的 summary 只能与重放结果核对，不能直接进入 selection 或 formal score。

## 4. 两个学习组件与一个控制组件

### 4.1 `p_old` 与 `p_cont`

`p_old` 是 Stage 4B 已绑定、冻结的 P0 predictor。`p_cont` 从同 lineage 的 P0 checkpoint warm start，
保持架构、损失和优化器语义不变，只在配置登记的历史 training roots 上补充连续状态覆盖，并严格匹配该
P0 receipt 的原始 optimizer-update 数。P0 checkpoint 内的 residual scale 在 runtime freeze 中独立读取并
绑定，P-cont 的监督归一化和部署 successor reconstruction 都必须使用同一个冻结值。它不按开发效果选择
epoch 或 seed。

每个 training job 的登记 `order_seed` 同时控制模型初始化、抽样顺序和全部训练随机性。模型 factory 在
隔离 RNG context 中初始化，不得消费或依赖调用者的隐式全局 RNG；training receipt 必须保存 warm-start
完成后的初始 model-state digest。训练开始前由 create-once journal 持久化绑定全部输入的 claim，最终只
接受第一次 final checkpoint；claim-only 崩溃不能靠重跑产生第二个随机结果。

Final checkpoint 必须使用 `write_registered_final_checkpoint` 或等价严格适配进行 create-once 发布，再由
`validate_registered_final_checkpoint_file` 从实际文件重新加载并交叉核对文件 SHA、登记参数
key/shape/dtype/layout schema、全部 tensor 有限、P-cont residual scale、payload model-state digest 与
training execution receipt 的实际
final-state digest。仅记录调用方声称的两个 digest 不构成有效 training receipt。

每个 job 必须在独立 worker process 入口调用 `seed_isolated_training_process(order_seed)`；并行只允许跨
进程，禁止在一个进程中用线程并行随机训练。严格 warm-start helper 同时验证登记架构、完整 P0 state，或
V2 state/output 加登记 seed 生成的零效应 rule branch。AdamW 参数集合、空初始 optimizer state、配置中的
学习率、weight decay、betas、eps、amsgrad、maximize、gradient clip，以及 V-cost loss 权重和温度均须在
每次实际训练路径中核对。

训练池对 L2/L3、两条 typed rules、五个 actions 和登记 transition types 做非空 cell 等概率有放回抽样；
再在 cell 内全部登记 `root × transform × state` rows 上均匀有放回抽样。底层数据来自全部公开可达
非终止状态及其真实一步 successor，并覆盖 D4 transforms。空 cell 只记录，不能复制或伪造样本来满足
表面平衡。

训练前必须把 canonical semantic row roster、按 `order_seed` 得到的有放回顺序、实际 latent tensor 内容及
其 V-JEPA/P0/P-cont producer 分别写入 schedule/materialization receipts。Materialization manifest 和 raw
tensors 留在服务器，只向外暴露 digest。训练器逐个 effective batch 核对精确 row 顺序、action/rule/exact
cost 标签及 tensor content digest，完成后生成 execution receipt。Schedule、materialization 及其他全部
预训练输入进入 create-once claim；schedule、materialization、execution 三份 receipts 共同进入最终
training receipt，不能事后手写替代。

### 4.2 `v2` 与 `v_cost`

`v2` 是 Stage 4B 已冻结的 action-listwise scalar readout，分数越大越好。`v_cost` 复用匹配 V2 checkpoint
的 state adapter 与 scalar head，并增加一个初始为零效应的 typed-rule condition branch；输出统一尺度的
remaining penalized primitive-action cost，数值越小越好。之所以必须显式给 rule，是因为相同视觉
successor 在 SAME/CROSS 下可能具有不同后续最短成本；若只给 successor latent，pointwise cost target 不是
输入的单值函数。

`v_cost` 同时看到真实 successor latent、P0 predicted successor latent 和匹配 P-cont predicted successor
latent；监督标签只由对应真实 transition 的 exact remaining cost 产生。Pointwise SmoothL1 与对所有并列
最优 actions 均匀分配 target mass 的 soft-listwise loss 同时使用，精确参数和训练预算只读配置。部署时
readout 只收到单个真实或预测 successor latent 与 typed rule，不能收到 action、当前状态或私有标签。

V-cost 抽样先在非空 `level × typed_rule × successor-latent-source` cells 间等概率有放回选择，再在所选
cell 的全部登记 `root × transform × state` rows 中均匀有放回选择；一个 row 的五个 actions 必须作为同一
listwise cell 共同进入 loss，不能拆散后改变 action 权重。空 cell 只记录并排除，不得伪造样本。

### 4.3 `stateless` 与 `g_guard`

Stateless controller 直接按 readout 原生方向排序并用登记 action order 破同分。`g_guard` 只能读取当前
level 内真实执行得到的 `(RGB hash, action, next RGB hash)`：先屏蔽已经实证为同状态 self-loop 的动作，
再屏蔽其已知真实 successor 落入最近真实状态窗口的短循环动作。若没有动作剩余，先放松短循环屏蔽；若
仍无动作，则回到未屏蔽的原始排序并记录 guard exhausted。

Guard 不能查询 predictor transition、exact solver、hidden mapping 或 gold path。Guard intervention、
self-loop、short-cycle、fallback 和 nonprogress 都是审计/诊断量，不从主分母删除。

Stage 6 bounded diagnostic 是只读的既有结果诊断：完整重放 1536 条正式 trajectories 后，按 arm×level
汇总且只以含 `decision_receipt` 的真实 JEPA 决策为分母。no-op 是 `INTERACT` 后 RGB 不变；self-loop 是
任意动作后 RGB 不变；repeated-state-action 是同一 level 内此前出现过相同 `(before RGB, action)`；
short-cycle 是非 self-loop successor 进入最近两个真实状态；nonprogress 是在真实 mapping 下 exact
remaining distance 未下降（不可达也计入）；V2 margin 是有效五动作 aggregate scores 的最大值减次大值。
任一 arm×level 无有效 margin 时诊断无效。该产物固定为 `diagnostic_only=true`、
`used_for_selection=false`，不能改变开发选择。

## 5. 三段数据角色与隔离

精确 historical/development roots、confirmation generator、D4 policy、lineages 与分母只在配置中登记。

### 5.1 Historical training

Training roots 来自 Stage 6 freshness 边界之前的 locked Cartesian stream，并按“此前从未出现的 canonical
L2+L3 pair”确定性选择。它们只训练 P-cont/V-cost；不能参与 recipe selection 或正式确认。

### 5.2 Exposed development

Development 精确复用 Stage 6 已暴露的 root manifest，并运行
`P-old/P-cont × V2/V-cost × stateless/G-guard` 全析因。全部 cells、mappings 和登记 development
lineages 必须完成，不能因中间效果差而停止。Development 只用于 recipe selection，不支持正式能力声明。

每条 development lineage 各自训练一份匹配其 P0/P-cont producer 的 V-cost；不跨 lineage 混合预测
latents。Lineages 和 mappings 均是 root 内重复测量，不增加统计样本数。

### 5.3 Unseen-topology confirmation

必须先对完整 development 做 exact replay，由 scorer 固定 selection lock；随后才可运行配置冻结的墙体
变异生成器。生成器将登记 seed 与完整 selection-lock SHA 做 domain separation，因此实际候选身份和 D4
分配在 lock 前不可物化。Selection-lock digest 仅作为事前登记的随机域；模型分数不得筛选或排序候选
topology。Freeze 前必须从具名历史来源重建并严格校验完整 exclusion union：Stage 4B prior union（含
legacy 与 Stage 4）、Stage 4B fresh confirmation、Stage 5 formal 与 bridge，以及作为前者子集的 Stage 6
L2/L3；登记计数为 L2=25、L3=676。生成器排除该 union 中任何 canonical D4 orbit，分别确定性地产生
64 个未见 L2
与 64 个未见 L3 orbit，再按登记 index 一一配对成 64 个 composite roots。这样 confirmation 不复用任何
历史单关 topology，且不同 composite roots 之间不共享 L2 或 L3 组件；其一对 transforms 再按 seed 做逐关
精确 D4 平衡。不得在 lock 前运行生成器、编码、查看或评分这些 roots。

仅为 confirmation 预留的 repair schedules 也必须晚于 lock；它们仍只使用 historical training population，
绝不使用新生成的 confirmation roots。由于预留训练和 root 生成都位于 lock 之后，服务器可按工程依赖
安排二者先后，但在任何情况下都不能让 confirmation 内容进入训练或 checkpoint selection。

Confirmation recipe lineages 各自绑定一条 Stage 6 primary-order P0/V2 base checkpoint。若锁定 recipe
需要 P-cont/V-cost，则从同一 base checkpoint warm start，使用未参加 development selection 的登记 order
schedules。Underlying base lineage 与 baseline 严格配对，但这些 lineage 仍只是 root 内重复测量；唯一
统计 `n` 是 canonical composite roots。Selected-true 和 selected-wrong 必须共享完全相同的 selected
checkpoint stack。

V-cost 的登记训练分布始终含 real/P-old/P-cont 三种 successor latents。因此只要 locked recipe 使用
V-cost，每条 confirmation recipe lineage 都必须先按预留 schedule 产生一个 P-cont 训练依赖；若 selected
predictor 仍是 P-old，该 P-cont 仅供 V-cost 构造训练输入，不能部署。精确工作集合只以 lock-bound training
job manifest 为准，不能手工漏掉辅助 job。

## 6. Development selection

八个 recipe 的完整定义、arm ID、复杂度和精确排序在配置中冻结。选择时按登记顺序逐项比较：先最大化
最差 lineage 的平均完成关数，再最大化最差 lineage 的完整 episode 完成率，再最小化最差 lineage 的
L2 cap rate，再最小化完整分母上的 root-first cost；只有此前完全同分才偏向更少 repair components，
最后按 arm ID 字典序破同分。

不能挑最好 seed、删失败 lineage、在看到效果后添加第九个 recipe、改 loss、改 guard 或改变排序。即使
八格全部表现差，也必须锁定规则所选 recipe，并在 confirmation 如实得到负结果。

Selection lock 除完整 development score 与十二份训练 receipt 外，还绑定完整 scientific freeze、由 receipts
推导的 development checkpoint-stack manifest、development exact execution audit 及其 bounded source
receipt。上述任一项未闭合，不得生成 lock 或运行 confirmation generator。

## 7. Confirmation 三臂

- `baseline_true_rule`：固定 P0/V2/stateless，直接提供 evaluator true typed rule；
- `selected_true_rule`：selection lock 指定的 recipe，直接提供同一 true typed rule；
- `selected_wrong_rule`：同一 selected checkpoint stack 与 controller，但提供 true rule 的确定性反规则。

三臂在同一 root×mapping×recipe-lineage block 内共享初态、cap 和 schedule，但使用独立 engine clone。
Wrong-rule arm 是受控机制对照，不模拟 Reader 错误。三臂无论表现如何都必须完成固定 roster。

## 8. Endpoint、统计与结果状态

唯一主比较为：

```text
baseline_true_rule cost − selected_true_rule cost
```

正值代表 selected repair 节省动作。规则敏感性比较为：

```text
selected_wrong_rule cost − selected_true_rule cost
```

L2 cap 对比使用相同方向。所有分析先在每个 root 内平均 mappings 与 confirmation recipe lineages，再以
roots 做登记的 paired percentile bootstrap。Mappings、lineages、levels、steps 和 actions 都不能冒充独立
样本。

Scorer 按配置的固定优先级产生唯一状态：合同无效、无 repair、正向但不确定、跨 lineage 不稳定、成本
改善但没有分布式完成/L2 cap 修复、缺少规则敏感性，或完整 qualification。Qualification 不要求任意
80%/95% 成功率；“分布式成功”只防止单 root 或单 lineage 偶然案例，精确最小计数在配置中冻结。

性能状态都必须在固定分母完成后判定，不是执行硬门。Primary 为负、CI 跨零、零完成、cap、self-loop、
invalid model output、fallback、guard exhausted 或 wrong-rule 无差异，都是有效模型结果。
任何 model output failure 固定执行 action index 0（`MOVE_UP`）并保留在分母；不得按当前状态另选 fallback。

## 9. 什么会使执行无效

以下威胁必须 fail closed：训练/开发/确认 identity 或隔离错误；confirmation 在 selection lock 前被物化；
错误的 V-JEPA/P0/V2 或 lineage binding；true/wrong rule 注入错误；private state 泄漏到 learned inference；
训练 schedule、离散标签、latent materialization、producer、residual scale、optimizer 或实际消费顺序不一致；
八格或三臂分母缺失/重复；按性能选择重跑；selected-true/wrong 没有共享 checkpoint；预测 latent 被递归
使用；未在首个模型调用前 claim、存在多个 final、恢复未复用 first-final、信任 aggregate 而没有 raw exact
replay；endpoint、cap、选择顺序、bootstrap 或 result-state 规则被改；scientific deviation 未建立新协议。

正式 runner 必须使用本包 `TrainingJobJournal`/`TrajectoryJournal` 或具备相同 create-once 语义的服务器
适配层；仅在事后手工构造 receipt 不满足此合同。训练 claim 绑定 job seed、初始 model-state 和全部注册
输入，逐步 decision receipt 绑定冻结 stack、当前真实编码、五个 successor identities、五个有限分数、
分数方向与输入 allowlist，replay 从该 payload 重算原生 action ranking。

以下通常只是环境问题：路径、CUDA/PyTorch 版本、GPU 数量、编码批大小、训练 microbatch 与
gradient accumulation 的组合、cache、Slurm 或兼容加载 API。服务器可修复并记录，但每次 optimizer
update 的 effective examples 必须固定为 128，且不得改变输入语义、checkpoint、更新预算、数据角色、固定分母或评分。

## 10. 有限诊断与回传边界

服务器可从只读 Stage 6 logs 生成按 arm×level 聚合的 no-op、重复状态/动作、短循环、V2 margin 和后续
实际分叉计数。这一步不增加模型调用、不重新评分 Stage 6，也不能改变 Stage 7 grid。Raw roots、RGB、
latents、actions、logits、paths、checkpoints、training logs 和 bootstrap draws 始终留在服务器。

Formal confirmation score 必须同时接收完整 scientific freeze、execution audit、bounded execution source
receipt 与显式 incident counts；只给一个自报 freeze digest 或省略 incident 文件均不合法。

对外只转达 scorer 生成并通过 schema 验证的 development capsule、selection-lock digest、confirmation
capsule、capsule digests、一句环境摘要及 deviation/incident 数量。接收端只能说“服务器内部 scorer
完成登记检查”，不能声称本地独立重放。

## 11. 声明边界

只有状态为 `QUALIFIED_CONTINUOUS_JEPA_CONTROLLER` 时，才可以声明：在本协议登记的未见 topology、确定性、
closed-two-rule SwitchDoor L2→L3 population 中，锁定的一步 JEPA repair pipeline 相对 concurrent
P0/V2/stateless interface 降低了惩罚动作成本、产生分布式完成、减少 L2 cap，且对提供的规则敏感。

该结果不能证明 LLM/Reader、belief correction、开放规则发现、递归世界模型规划、V-JEPA representation
learning、任一单因素的独立因果贡献、其他环境或一般 ARC-AGI-3 能力。
