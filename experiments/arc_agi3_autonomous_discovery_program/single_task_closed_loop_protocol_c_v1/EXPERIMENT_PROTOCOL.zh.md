# SwitchDoor 单任务闭环 Protocol C v1：正式实验协议

状态：**科学设计已冻结，尚无 Protocol C confirmation 结果。**

协议 ID：`switchdoor-single-task-protocol-c-v1`

本目录的 [`config/experiment.json`](config/experiment.json) 是唯一机器科学事实源。本文只解释其
含义；若文字与配置不一致，必须停止并修正文档，不能绕过配置继续运行。

## 1. 唯一研究问题

实验 A 已分别检验 frozen Reader 在 exact downstream 下的行为价值，实验 B 已分别检验 frozen
rule-conditioned predictor 对有限 typed-rule effect 表的消费能力；C0 只验收二者的实际接口链路。
Protocol C 不再训练模型，也不重复这些资格化实验，只回答：

> 将 frozen A Reader 与 frozen B rule-conditioned predictor 接入同一闭环后，在 fresh canonical
> roots 上，保留真实 L1 证据形成的 verified belief，相比在跨关时把 belief 重置为 `UNKNOWN`，
> 是否降低 L2/L3 的动作成本？

本轮唯一处理变量是“跨关保留或重置 verified belief”。两臂共享完全相同的 L1 receipt 与 L2
初始状态，并使用相同的状态表示、事实更新规则和控制律；介入后实际动作、状态与事实历史可以因
处理效应而分化。模型、root、D4、预算、planner、fallback、scorer 和运行条件全部固定。

## 2. 明确不做

- 不训练、微调或选择任何 Reader/predictor 权重；
- 不增加 rule-blind、oracle-rule、exact-next 或其他性能 arm；
- 不增加 development 性能预实验、更多 roots、更多 seeds 或超参数 sweep；
- 不重新评分 A/B/C0 为 Protocol C 结果；
- 不在 L2/L3 再调用 Reader；
- 不让 exact-rule dynamics 生成 learned branch 的计划；
- 不因 confirmation 中的低分、错误或负效应换 root、换 checkpoint 或重跑错题；
- 不宣称 unseen Reader prompt、unseen predictor semantics、联合训练、JEPA 必要性、开放机制发现、
  ARC-AGI-3 完成或一般世界模型能力。

## 3. 数据、freshness 与独立单位

### 3.1 Fresh confirmation roots

Protocol C 使用配置登记的 candidate stream 固定区间，得到 64 个新的三关 canonical base roots。
这些 roots 必须在任何模型调用前生成、资格化并冻结；不得按 learned outcome 过滤或替换。

每个 root 必须通过纯 model-free 检查：

- 三关在两种 mapping 下均可解；
- same/cross twins 每关初始公开 RGB 相同；
- 每个 root/level 的 same/cross oracle 最短动作数相等；
- L1 红开关真实交互产生能区分 mapping 的公开效果；
- L2/L3 首个功能性开关随 mapping 翻转；
- exact reference 下 Full Carry 相对 UNKNOWN reset 存在正的动作成本 headroom。

`canonical_root_id` 对完整三关的 D4 orbit 不变。Protocol C root IDs 及其完整 D4 orbit 必须与 A 的
train/development/confirmation 以及 C0 development root 零重叠。每个 root 只使用配置预分配的一组
三关 D4 transforms，并在 64 roots 上精确平衡。

### 3.2 统计单位与嵌套重复

独立统计单位只有 64 个 canonical base roots。以下全部嵌套在 root 内，不增加统计 `n`：

- same/cross 两个 mapping twins；
- 三个配对 model seeds；
- Full Carry 与 Level Reset 两个 arms；
- L2/L3 两个 level outcomes；
- 每一步 planner expansion、predictor request 和真实环境 action。

Reader 看到的抽象 factual-event prompt 可以与 A 训练/评价中登记的有限签名重复，因此本实验不
把 Reader 输出解释为 held-out prompt/history 泛化。

## 4. 两臂配对设计

每个 `canonical root × mapping twin × paired model seed` 构成一个 run block。Reader seed `s` 只能
与 B conditioned predictor seed `s` 配对。block 内先产生一次共享 L1 acquisition，再按冻结的随机
顺序执行两个下游 arms。

### 4.1 共享 L1 acquisition

1. 从真实 L1 RGB 经 frozen `PublicRGBParser` 恢复公开 layout/state。
2. 只使用公开几何到达红开关，真实执行一次 informative `INTERACT`。
3. 由真实前后 RGB 写入 factual `EventLedger`；true mapping 不进入 Reader。
4. 仅在这条 informative event 后调用一次对应 seed 的 frozen Reader。
5. raw output 严格 parse，再经 frozen verifier 更新 `RuleBelief`；禁止自动修复或 oracle 校正。
6. Reader 输出不参与 L1 action selection；继续使用登记的 public UNKNOWN controller、公开几何与
   真实可见门状态到达 L1 goal，进入 L2；不再调用 Reader。
7. 冻结 acquisition receipt、完整事实历史、verified belief 与 L2 初始 RGB hash，供两臂共同引用。

实现可采用不可变快照或确定性 replay，但两臂的 L1 acquisition ID、Reader output、事实历史与 L2
起始 RGB 必须完全相同。replay 只是工程实现，不能产生第二次 Reader query 或新的统计单位。

### 4.2 Full Carry

保留 L1 verified belief 进入 L2/L3。belief 为已知规则时，BFS 的每个
`INTERACT` imagined transition 必须调用同 seed 的 frozen rule-conditioned predictor；MOVE 只使用
rule-independent 公开几何。若 belief 为 `UNKNOWN`，或 predictor-backed BFS 无 plan，分别走配置
登记的显式 fallback，绝不注入 oracle rule。

### 4.3 Level Reset

在进入 L2、进入 L3 时，仅把 verified belief 重置为 `UNKNOWN`；完整事实审计日志与其他控制输入
仍按 Full Carry 的相同规则保留。该 arm 只运行登记的 public UNKNOWN fallback，predictor request
必须为 0。两臂除此之外使用相同的环境、checkpoint pairing、起点、动作预算、action order、parser、
effect adapter 和 scorer。

### 4.4 L2/L3 真实闭环

每个真实 step 都执行：当前 RGB parse → 公开状态 planner → 选择一个动作 → 环境真实执行 → 新 RGB
parse → 只把真实 transition 写入 factual ledger → 重新规划。learned predictor 只输出
`NO_CHANGE / OPEN_RED / OPEN_BLUE`，imagined successor 永远不能更新 factual ledger 或 belief。

## 5. 固定分母与失败语义

配置登记的固定分母为：

- `64 roots × 2 mappings × 3 seeds = 384` 个共享 acquisition receipts；
- `384 acquisitions × 2 arms = 768` 个 downstream trajectory rows；
- 每条 trajectory 固定包含 L2、L3 两个 level outcomes，共 1536 个 level rows。

每个 level 的 action cap 是私有 oracle 最短动作数的三倍；oracle 信息只进入资格化与 scorer，不能
进入模型或非 oracle action selection。完成关按实际动作数计分；失败、未到达或 action cap 按冻结
penalty 计分。

Reader `UNKNOWN`、拒绝、格式错、模型 query timeout，predictor 非法输出或合法的无 plan，fallback、
`NO_ACTION`、action-cap 和 episode failure 都保留在固定分母。semantic retry 为 0。Reader worker
启动失败、predictor 运行时异常、加载/OOM/进程崩溃等基础设施事故只允许在同一 `c_binding_id` 下
补齐完全相同且从未声明调用的缺失阶段并登记 incident；不能把缺失 block 伪造成模型失败行。若
调用前 intent 已落盘但 stage 未落盘，调用是否发生已不确定，自动重试必须 fail closed。
正式 TIMEOUT 必须达到至少登记的 `0.99 × 120s` 硬截止；提前抛出的 timeout 是基础设施失败。
任何 `CONTRACT_INVALID` incident 都永久阻止当前 binding 的 confirmation；不能靠事后修改 ledger
声明解决。只有完成全部登记 block/stage/phase 并经最终深度重放的基础设施 incident 可记为闭合。

## 6. 随机化、指标与分析

运行顺序固定为 model seed 0、1、2 三个批次；每个 seed 批次内的 block 顺序由登记 seed 随机化，
且两臂分别恰好有 64 个 block 先执行。D4 assignment 和 bootstrap 使用各自独立固定 seed。不得
根据中间输出改变后续顺序或样本。

主指标是 L2/L3 的 oracle-normalized penalized action cost：完成时为实际动作数除以 oracle 动作数，
失败时为 action cap 除以 oracle 动作数；L2/L3 先在 trajectory 内等权平均。

唯一主比较为：

```text
Level Reset cost - Full Carry cost
```

正值有利于 Full Carry。评分顺序固定为：逐 level → trajectory 内 L2/L3 平均 → root/arm 内平均两种
mapping 与三个 seeds → root 内两臂配对差 → 只重采样 canonical roots。使用配置登记的 two-sided
95% root-first paired percentile bootstrap。

只有在完整分母运行结束后，主差 CI 下界高于 0，且配置要求的每个 mapping/seed 均存在实际进入
predictor-backed planner 的 Full Carry trajectory，才支持主张。该规则是结果解释规则，不是运行
停止门；不成立时仍是完整、有效的零效应或负结果。

完成率、first-functional-switch alignment、Reader outcome、predictor request/effect exact、fallback、
predictor invalid、Reader timeout 与 action-cap counts 都是预注册诊断，不能替代主指标。

## 7. Public/private 防火墙

- Reader 实际输入只能是 `Event.to_model_dict()` 的 factual events；
- predictor 实际输入只能是当前 public RGB parse 得到的 switch color、门开闭、candidate action 和
  verified typed rule；
- root/split/D4/seed/checkpoint path 只作 provenance，不进入模型输入；
- true mapping、oracle distances/actions、符号私有 state 和未来 RGB 只在 environment/scorer 域；
- exact helper 只作 root qualification、headroom 和评分，learned branch 禁止调用；
- predicted 和 factual successors 必须使用不同字段/类型；
- Level Reset 中 `UNKNOWN` 不得静默编译成 SAME/CROSS，也不得调用 predictor。

每次 Reader/predictor 调用都应保存实际序列化输入；planner trace 保存 expanded candidates、请求、
响应、计划、首动作及真实 action receipt，使上述边界可直接复核。

## 8. Freeze、正式运行与工件

正式 confirmation 第一次模型调用前，服务器必须：

1. 唯一解析并验证 A/B 正式工件与 C0 `C0_GO_TO_PROTOCOL_C_FREEZE` 的四件原始工件；
2. 生成并审计 fresh-root manifest、D4 与完整 run schedule；
3. 绑定三个 Reader adapters、三个 conditioned predictor checkpoints、base/prompt/parser/verifier/
   planner/effect adapter/scorer 身份；
4. 证明全部模型 frozen/eval、optimizer steps 为 0；
5. 原子写出不可变 `protocol_c_freeze.json` 与 `c_binding_id`。

base model 必须机械验证为 A 冻结身份：使用明确的 Hugging Face commit 解析 snapshot，或对本地
model tree 计算并复核 SHA-256；Reader system prompt SHA-256 同时进入 C binding，并在 freeze、run、
stage replay 与 score 时复核。另在 run output 之外声明一个持久 `confirmation_lease_path`；`run-c`
原子创建绑定 freeze/output 的 lease，并在相邻 `.phases` 目录保留 1152 个 persistent claims。它在
同一事前登记 lease 路径下阻止复制、删除本地 stage 后重跑；跨路径唯一性由服务器实验登记治理。

正式运行把 acquisition 与每个 arm 分阶段原子落盘；恢复时先深度回放已落盘阶段，只补同一
`c_binding_id` 下尚未声明调用的下一阶段，不能覆盖已完成阶段或重新查询已落盘的 Reader output。
首次运行会在创建外部 lease/consumption 前对三个 Reader seed 做 query-free loader/device preflight；
只有三者都产生合法 frozen/eval load receipt 后才消费唯一 confirmation。preflight 失败时尚未发生
正式模型 query，可修复兼容层并在新的空目录重新 freeze；lease 创建后不得改源码继续混跑。
Reader loader/device 校验完成后，在 acquisition query IPC send 紧前写 claim；每个 arm 在执行前
写 claim。local intent 与 output 外 persistent claim 必须成对；若 claim 存在而结果 stage 不存在，
必须报告基础设施未完成，不得删除 claim、猜测并自动再调用。正式
输出至少包括 root manifest、freeze、consumption、execution receipt、384 个 block receipts、全部
acquisition/arm staging phases、384 行 acquisitions、768 行 trajectories、score、一次性 confirmation
receipt 和唯一 human server return。所有机器工件必须携带同一个 `c_binding_id`；不得混合不同
binding 的部分结果。

## 9. 必须 fail closed

配置 `validity_fail_closed` 列表是规范。核心威胁包括：A/B/C0 身份不闭合、fresh root/D4 overlap、
root 资格化失败、seed/checkpoint 错配、twins 在首个真实规则效果前不同、private/oracle/future 泄漏、
Full Carry 绕过 conditioned predictor、Level Reset 在 UNKNOWN 时调用 predictor、prediction 污染
fact/belief、两臂未共享同一 acquisition、固定行缺失/重复/选择性重跑，以及 confirmation 后改变
checkpoint、prompt、预算、planner、scorer 或分析。

CUDA、依赖版本、设备拓扑、缓存、绝对路径、兼容加载 API 不同默认只记录和适配。低完成率、
Reader 的登记模型结果、predictor 非法输出或无 plan、Full Carry 不优于 Level Reset，以及负或
不确定效应都不是有效性失败；predictor 运行时异常仍属于必须补齐的基础设施事故。

## 10. 允许的结论

正结果最多说明：在登记的、D4 平衡且通过 model-free 正 headroom 资格化的
canonical-topology-v2 fresh roots，以及登记的公开 parser、BFS 与 fallback 下，冻结 A Reader 的
verified belief 与冻结 B finite-domain effect predictor 能组合起来改善 L2/L3 闭环行为。它不估计
全部 canonical-topology-v2 roots 上的无条件效应，也不是 unseen Reader 输入或 predictor 语义泛化
证据，不支持联合训练、JEPA 必要性、开放机制发现、ARC-AGI-3 完成或一般世界模型结论。
