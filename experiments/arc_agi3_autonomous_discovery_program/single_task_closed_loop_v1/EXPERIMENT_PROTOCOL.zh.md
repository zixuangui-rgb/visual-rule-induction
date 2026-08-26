# SwitchDoor 单任务闭环 v1：正式实验协议

状态：科学设计已明确，尚无正式训练或 confirmation 结果。所有精确枚举、样本数、seed、
arm 和指标以 [`config/experiment.json`](config/experiment.json) 为唯一机器事实源。

## 1. 为什么拆成两个协议

本包只回答一个总问题：L1 的真实 RGB—动作反馈形成的规则信息，是否会沿着可审计接口
改变后续预测与动作。

为避免一次失败无法归因，正式工作拆成两个可以并行、互不依赖的协议：

- **协议 A：Reader + exact dynamics/planner**。只训练规则 reader，下游使用固定的精确规则
  分支动力学与 planner，检验跨关保留真实历史和 belief 是否有用。
- **协议 B：oracle typed rule + tiny effect predictor**。不给 reader 参与，直接提供正确 typed
  rule，只训练很小的 effect predictor，检验 predictor 是否真正消费规则输入。

两个协议不得联合训练，也不根据一边的 confirmation 结果改另一边。把二者接成 learned
端到端系统属于未来协议 C，不在本包内。

## 2. 共享数据与独立单位

协议 A 的闭环评价使用同一份 `canonical-topology-v2` 数据身份。一个 canonical base root 在
D4 变换前就必须具有真实的结构差异；仅改变旋转/镜像或重复抽到同一个三关 transform
triple，不能产生新的独立单位。协议 B 学习的是一个只有 120 个 cell 的有限 typed-effect
语义表；它复用相同的公开 RGB parser 接口，但不能把重复 topology root 当成新的 B 样本。

独立统计单位是完整三关的 **canonical base root**。以下内容都嵌套在 root 内，不扩大
统计样本数：

- same/cross 两个规则 twin；
- D4 orbit 的全部成员；
- 每个 root 派生的多个历史实例和 transition query 实例；
- 三个模型训练 seed；
- 同一 root 上的全部 arms。

train、development、confirmation 按 canonical base root 及其全部派生实例整体隔离；这不
意味着 Reader 看见的抽象 prompt 值跨 split 唯一。事实上本协议的相同 model-visible 事件
prompt 会在三组 split 重复，它们不能被当成 held-out 单位或额外统计 `n`。数据
生成后必须先验证 topology 身份、可解性、same/cross 初始相等、路线难度配对和 public/private
防火墙，再允许训练。三关仍固定为 7×7、7×7、11×11，动作和 `open_only` 机制不变；L1
的所有 arms 都必须先到达并交互红开关、获得一条能区分规则的真实反馈，才允许生成任何
直达 goal 的计划；L2/L3 的首个功能性开关必须随规则翻转。模型运行前还要用
私有 solver 验证 paired twins 上“正确 carry”相对 `UNKNOWN` reset 确有动作成本 headroom，
否则主比较没有测量能力。当前仅含固定模板与 D4 的环境 v1 可以继续作为 Web 体验和接口
正控，不能冒充正式 learned split。

## 3. 模型可见信息与事实账本

模型只能接收注册的当前 RGB、合法动作、事实状态、上一动作，以及截至当前时刻已经真实
发生的公开历史。root、split、D4、隐藏 mapping、符号坐标、私有门状态、oracle 动作、未来帧
和 oracle 距离均不可成为模型特征。

事实账本只写入真实 `(o_t, a_t, o_{t+1}, status)`。predicted successor 只能进入候选评估，
不能写回事实账本，也不能为自身增加 belief 权重。

协议 A 的 reader 接收由公开 RGB 前缀提取的注册事实事件，不直接读取私有符号状态。原始
frame hash 保留在闭环 trace 中用于审计，但不作为 Reader 的额外特征。公开事件提取器是
冻结程序，不属于本轮训练变量；因此 A 检验的是事实历史到 typed rule 的读取与跨关使用，
不把感知能力混进同一个比较。

统一规则工件只有：

```text
mapping: SAME_COLOR | CROSS_COLOR | UNKNOWN
supporting_event_ids: [...]
contradicting_event_ids: [...]
```

reader 的自由文本可留作审计，但 verifier、predictor 和 planner 只能消费这一 typed artifact。
Reader 查询严格限于 L1 初始与 L1 `INTERACT` 后；L2/L3 不再调用 Reader。Full Carry 让固定
planner 直接消费 L1 形成并保留的 verified belief；Level Reset 清空后保持 typed belief 为
`UNKNOWN`。当 belief 为 `UNKNOWN` 时，fallback planner 仍可使用当前公开几何、真实门变化和
本关已尝试 probe，但不能把这些事实静默编译成隐藏规则，也不能让旧关 probe 污染当前探索。

## 4. 协议 A：Reader + exact dynamics/planner

### 4.1 唯一问题

当精确 rule-branch dynamics 和固定 planner 已经可用时，从 L1 真实历史读取并跨关保留的
belief，是否比换关时清空历史和 belief 更节省 L2/L3 动作？

本协议只训练 Qwen3.5-9B reader 的 LoRA。公开事件提取器、事实账本、verifier、belief
updater、compiler、exact dynamics 和 planner 均为固定程序。reader 在无证据或 no-op 历史上必须允许输出
`UNKNOWN`；有信息的判断必须引用真实 event ID。Reader 解析失败、超时和无效引用进入固定
分母。L2/L3 禁止 Reader query，避免把未登记的下游历史 prompt 混入 carry 对比。

### 4.2 完整 episode arms

- **Full Carry**：保留 L1 事实账本和 verified belief 到 L2、L3；下游不重读 Reader。
- **Level Reset**：换关时清空跨关上下文并把 typed belief 置为 `UNKNOWN`；L2/L3 不调用
  Reader，固定 fallback 只能响应本关公开事实与已尝试 probe。
- **Oracle Rule**：向同一个 exact dynamics/planner 提供正确 typed rule，不让 reader 输出
  控制动作，用于测量 reader 之后的下游上界。

三个条件除上述唯一变化外，root、mapping twin、动作预算、planner、解码预算、scorer 和
同 seed checkpoint 均相同。L1 的注册红开关 discovery policy 也完全相同；topology 审计会
逐 `root × mapping` 重放实际 planner，scorer 会拒绝没有该 informative red probe 的正式 row。

### 4.3 廉价配对机制 assay

- **History Swap**：固定 L2 起始 RGB 和请求，只交换同 root 两个 twins 的真实 L1 历史。
  检查 reader/belief 是否按证据方向翻转。
- **Typed Rule Flip**：固定 state 与候选动作，只把同一 typed artifact 从 `SAME_COLOR` 换成
  `CROSS_COLOR`。检查 exact rule-branch effect 与首个功能性开关选择是否按机制翻转。

这两项不需要再跑完整三关，不能被包装成额外独立样本。

Reader 的公开事件接口是一个登记的有限函数域：每个 split 都只有 10 个唯一 model-visible
prompt，按四种 view 分别为 `1/1/4/4`；train、development、confirmation 的 10 个签名完全
重合。History Swap 只有 4 个唯一 `(same prompt, cross prompt)` pair。故 prefix 与 History
Swap 按每个模型 seed 的唯一签名做 exact census，不给采样区间；同一签名在不同 roots 的
重复不能扩大分母。它们只资格化训练见过的有限事件读取接口，不支持 held-out history 或
Reader root 泛化。参考 runner 每个 seed 只执行 10 个唯一 assay prompt，并从 8 个 informative
结果直接组成 4 对 History Swap。正式 episode 只会触发其中 9 个签名（不含独立 no-op assay），
每个 learned arm cell 恰有 2 次 L1 Reader call。`audit-reader-signatures` 会先对全部
`split × root × mapping` 的公开 RGB 历史做有限域穷举，再用真正的三关 runner 对每个 split
的 8 个唯一 informative 签名分别回放 Full Carry 和 Level Reset（16 个代表 cell）；由于分析
单位是唯一 model-visible prompt，而两臂的 L1 调用路径相同，这恰好覆盖 9 个正式签名并证明
它们都属于 train 的 10-signature 集合，不把等价 root 重复伪装成额外样本。

### 4.4 主结果

主指标为 L2/L3 的 oracle-normalized penalized action cost。完成关使用实际动作数除以私有
oracle 最短动作数；失败或未到达关使用冻结 action cap 除以 oracle 动作数。L2、L3 取平均。

主要配对差定义为：

```text
Level Reset cost - Full Carry cost
```

正值有利于 Full Carry。三关完成率、reader exact、`UNKNOWN` exact、history flip、typed-rule
effect/action flip、无效输出、超时和被拒 Reader proposal 后的恢复均为机制诊断，不能替代
主结果。verifier 不允许未根据事实的错误规则进入 belief，因此不登记不可实现的“错误 belief
恢复”指标。

## 5. 协议 B：Oracle typed rule + tiny effect predictor

### 5.1 唯一问题

在正确 typed rule 已提供时，一个容量匹配的小型 predictor，是否比看不到规则的匹配模型
更准确地执行完整有限语义表中的规则相关开门效果？

本协议没有 reader。输入只包含冻结公开 RGB parser 可得到的“脚下开关颜色、两扇门当前
开闭”、一个候选动作和 oracle typed-rule channel；输出严格为
`NO_CHANGE / OPEN_RED / OPEN_BLUE`。移动、碰墙、goal status 与导航继续由精确公开动力学
处理，不让小模型重复学习已知机制。它不生成未来 RGB、不递归 rollout，也不训练 planner。

上述输入空间完整枚举为 `3 × 4 × 5 × 2 = 120` 个 cell，其中有 6 个固定其他输入、只翻转
typed rule 就必须改变标签的配对 cell。这里训练与评分的是完整有限语义表，因此结果是
**功能拟合资格化**，不是 held-out 视觉、新 topology 或统计泛化证据。完整枚举的精确率是
有限总体 census，不对重复 root bootstrap，也不给它伪造采样置信区间。

### 5.2 Arms

- **Rule-conditioned**：训练和评价时接收正确 oracle typed rule。
- **Rule-blind**：使用相同输入宽度、架构、参数量、120 个训练 cells、优化预算和 seeded
  initialization，但 typed-rule channel 固定为注册的全零 mask。
- **Exact-next**：用精确 `open_only` 语义返回同一三类 effect，作为 scorer 接口正控。

主指标是完整 120-cell 表上的三类 effect 精确率，主要差为
`Rule-conditioned - Rule-blind`。6 个信息性 typed-rule pairs 的方向一致性、规则无关 cell
一致性、参数量匹配和 exact-next 全表精确是机制诊断。B 结论要求三个 seed 的 conditioned
exact 都高于 matched blind 且都正确完成 6/6 方向翻转，并要求容量匹配与 exact-next 120/120；
单纯训练表准确率高但方向干预失败不能算消费了规则。正式命令保留每个 learned seed/arm 的
120 行预测以及一份 120 行 exact-next 正控，共 840 行可复核 census。

## 6. 训练、开发和冻结

每个 learned 模块只注册一套训练 recipe，使用配置中的三个 seed。协议 A 与 B 分开训练，
不共享 learned checkpoint，不联合微调。development 只用于确认接口和固定 recipe；每个 seed
都使用同一个注册最终 epoch，不选择最好 epoch 或最好 seed，也不做大规模超参数或 prompt
sweep。

confirmation 暴露前必须用 `freeze-a` 冻结：数据和 split、实际模型/checkpoint、prompt 与解析
schema、planner、action cap、arm schedule、scorer 和分析代码。confirmation 只运行一次并写
完成 receipt。基础设施事故只能在同一 freeze 下补齐尚未完成的同一注册请求并留下 incident；
不能换 seed、改 prompt 或只重跑错题。无法由 trace 重放证明的 deterministic parser/planner
停止属于缺失 cell，scorer 必须拒绝，不能把它伪装成惩罚性能行；Reader 模型输出失败和已完整
重放的 action-cap episode 才按登记规则留在分母。Reader 每次生成登记 120 秒限制；参考 CLI
使用生成器软限制，服务器执行层必须补独立进程硬超时，使模型 query timeout 留在固定分母。

## 7. 配对、随机化与统计

执行 block 是 `canonical_base_root × model_seed`。block 内包含两个 mapping twins 和该协议的
全部 arms；按配置 seed 随机化执行顺序。若后端必须采样，各 arms 使用相同随机数；默认采用
确定性解码。

协议 A 的闭环评分顺序固定为：先逐请求计分，再在 episode 内聚合 Reader technical query，
然后在 root 内等权平均 mapping twins 和模型 seeds，最后形成 root 内 arm 配对差。主指标、
完成率、无效/拒绝输出率、超时率和 rejected-proposal 恢复率对 root 内均值做 root-first
percentile bootstrap；原始 Reader query numerator/denominator只作描述，不能让 call 多的
episode 获得更高权重。Reader prefix/History Swap 改按唯一 model-visible prompt/signature pair
做每 seed 的有限 exact census，不使用 root 区间；确定性的 Typed Rule Flip 按注册查询做 exact
census，也不使用采样区间。协议 B 对完整有限表逐 cell 报告三个 seed 的 exact census，不使用
root-first 区间。

每个协议只有一个主比较。A 要求主对比区间下界高于 0、每个模型 seed 的 4/4 唯一 History
Swap pairs 全部通过，并要求确定性的 Typed Rule Flip effect/action 注册查询全部通过；B 要求
每个 seed 的 conditioned exact 高于 blind、6/6 方向翻转、容量匹配且 exact-next 120/120。
它们都是全部运行结束后的解释规则，不是性能停止门；所有预注册条件无论分数高低都必须完成。

## 8. 有效性硬门

以下问题会破坏研究问题，应 fail closed、修复并重新登记受影响运行：

- canonical topology、D4 orbit、twin 或某 root 的派生 history/transition 实例跨 split；
- 重复 D4 triple 被当成新独立 root；
- 把跨 split 重复的相同 Reader prompt 签名计作独立样本或声称 held-out Reader 泛化；
- same/cross twins 在首个真实规则反馈前不一致；
- 私有规则、符号状态、未来信息或 oracle action 进入模型输入；
- prediction 写入事实账本或更新 belief；
- arms 使用不同的非注册 checkpoint、预算、prompt、planner 或 scorer；
- confirmation 用于选择、合法失败被删出分母或选择性重跑；
- 结果不能绑定到 root、arm、seed、输入、checkpoint 和完整 trace。

模型准确率低、恒猜、格式错误多、Full Carry 不优于 Level Reset、Rule-conditioned 不优于
Rule-blind 都是有效结果，不是停止实验的理由。

## 9. 允许的结论

若 A 的主比较与 history/rule/action 方向性机制同时成立，只能说明在本受控环境分布的未用于
Reader 训练的 canonical downstream roots 上，一个通过有限训练见过 prompt 功能资格化的
Reader 所形成的 verified rule belief 能被跨关复用并改变后续行为；不能把它解释为 Reader
对未见 history/root 的泛化。若 B 同时优于
Rule-blind 且三个 seed 的 6/6 typed-rule flip 都成立，只能额外说明 tiny predictor 能拟合并
消费这个注册有限表中的 typed rule；不能说它在未见视觉或新 topology 上泛化。

因为 A、B 没有联合训练，本包不能声称完整 learned 端到端系统已经成立；也不能声称 JEPA
必要、Qwen 优于其他 reader、能够发现规则表外机制、完成 ARC-AGI-3 或获得通用世界模型。

## 10. 交付

服务器最终只返回一份按
[`SERVER_RETURN_TEMPLATE.zh.md`](SERVER_RETURN_TEMPLATE.zh.md) 填写的 Markdown。原始 frames、
rows、checkpoints 和日志保留在服务器，并在返回文档登记路径、数量和必要身份。代码测试、
readiness 和正式模型结果必须分别报告。
