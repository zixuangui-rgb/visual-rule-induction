# SwitchDoor J8 短程 predicted-latent 动作策略 SFT 协议

机器可读科学事实只由 `config/experiment.json` 定义；本文解释其含义，不另设一套参数。

## 1. 唯一问题

J6 已建立 observed JEPA latent 到 LLM 的监督接口，J7 又表明短程 predicted latent
进入该接口后仍保留相当一部分规则信息。J8 不再只验证表示，而是问：

> 在相同数据、模型起点和训练预算下，为策略展示冻结 J2f 对五个候选动作预测的
> one-step latent 后果，是否比把当前 latent 在五个分支中原样重复，更有助于选择
> 下一动作并完成未进入 J8 训练与选择的 SwitchDoor 闭环任务？

本轮是监督策略学习，不是强化学习。精确环境规划器产生训练动作标签，但其私有状态、
规则、坐标和计划都不进入模型输入。

## 2. 输入与短程分支

每次决策都从真实环境截至当前的完整观测历史开始：

```text
support: H0, INTERACT, H1, INTERACT, H2
query:   Q0, a0, Q1, a1, ... , Qt
```

其中每个 H/Q 都是冻结 V-JEPA 产生的 latent，query 中的动作是已经真实执行的公开动作。
完整 query latent-action history 在两臂中完全相同且不截断；这使模型有机会从视觉后果和
动作序列推断 response 任务要求的 switch 互动次数，而无需任何显式 counter。

从当前 `z(Qt)` 枚举五个候选动作。`predicted_branches` 使用：

```text
branch(a) = frozen J2f P(support context, z(Qt), a)
```

`current_repeat` 则令五个 `branch(a)` 都等于 `z(Qt)`。两臂都同时看到三帧 support、
完整 query history、公开任务目标、五个动作名和五个分支 latent；条件名称不进入输入。
因此唯一操纵变量是分支是否携带 action-conditioned predicted consequence。

LLM 不收到 RGB、probe/observer JSON、符号状态、对象坐标、显式互动计数、gold rule、
gold action、oracle plan、样本身份、路径或 scorer metadata。

## 3. 数据与任务

所有 split 以 root 为独立单位，并排除 root、D4 几何加全局颜色交换语义轨道以及精确
渲染图片的跨 split 重叠。每个 root 含 C0–C3 四规则和两个任务：

正式生成还排除包内冻结 registry 中 J2--J7 已使用的 6,620 条完整布局语义轨道；这里的
语义单位包含 agent start，因此只能声称“完整任务布局未复用”，不能额外声称忽略起点后
静态墙体结构也从未出现。

- `mapping_critical`：到达公开 goal 的路线要求 MOVE 与 INTERACT，并依赖正确的
  switch-door mapping；
- `response_critical`：公开目标要求每种 switch 至少互动两次、最终两门都打开并到达
  goal，因此需要从完整 query history 中理解 `open_only/toggle` 的后果。

每个 root/rule/task 注册两个唯一最优训练决策：一个 gold MOVE、一个 gold INTERACT。
四个 MOVE 方向的实际分布必须按 split 报告，但不为了凑成机械的完全相等而反复筛题；
root/rule/task 等权采样负责避免长轨迹支配训练。精确 split 数量、总决策数与 action cap
见机器配置。
每个 role 的布局还会由冻结 split RNG 独立施加一次均匀 D4 旋转/镜像，并报告实际分布，
从而避免“起点总在上/左、目标总在下/右”的导航捷径；同一 root 内 C0–C3 仍共享同一布局。
训练标签来自真实 gold 环境中的唯一最优下一动作。confirmation 不进入 prompt、训练、
checkpoint、recipe 或是否继续运行的选择。

两类任务对隐藏规则的审计边界不同。`mapping_critical` 要求存在同一任务状态下因 mapping
不同而改变最优动作的证据。`response_critical` 中，`open_only` 与 `toggle` 往往先执行相同
动作、随后才产生不同的可见门状态，因此不伪造“同一状态下首动作必然不同”的条件；它改用
完整轨迹、规则翻转后的计划迁移失败方向以及逐 role 闭环成功率来检验 response 动力学。
特别是 toggle 的三次互动计划在 open-only 下仍可能成功，所以只要求每条 response factor
edge 至少一个事前记录的迁移方向失败，而不要求逻辑上不可能的双向失败。
因此 response role 是 episode-level response-sensitive，并不保证每个注册 decision 都对
response flip 改变最优下一动作。若 combined 提升仅来自 mapping role，结论必须限定为
mapping 分支受益，不能声称两个规则字段都从 predictor 获益。

## 4. 模型与训练

冻结 V-JEPA encoder 和一个事前固定的 J2f checkpoint。两臂从同一个事前固定的 J6
projector/Qwen 起点分别训练：

- 更新 J6 projector；
- 更新语言主干上的 rank-16 LoRA；
- 冻结语言模型 base weights、embedding 与 LM head；
- 使用三个配对训练 seed、固定三个 epoch；
- 两臂在所有 arm-specific artifact 加载完成后再次用对应 seed 重置随机流，
  使 LoRA dropout 等训练随机性按 seed 配对；
- 不早停，不用 dev 选 epoch，所有正式模型均使用 epoch 3。

每个 arm/seed 每 epoch 有 16,384 个注册决策，三 epoch 为 49,152 次样本呈现；两臂三个
seed 合计 294,912 次。这里的 decision 和 seed 都不是统计独立样本，最终统计单位仍是 root。

训练损失只覆盖 canonical action target token。正式推理不依赖自由生成，而是对五个
canonical action 字符串计算长度归一化条件似然并取最高者；完全并列时使用配置中的固定顺序。

## 5. 一个包内的四个阶段

1. **Preflight**：在独立 preflight roots 上检查数据可解、完整 history、两臂配对、
   artifact 身份、五分支语义和有限计算。能力分数低不阻止后续阶段。
2. **裸基线**：在 dev 上以未经过 J8 训练的 J6 起点运行两种输入臂，只记录起点表现；
   不据此改 prompt、recipe、epoch、seed 或取消训练。
3. **正式训练**：两臂各自完成三个配对 seed 的固定三 epoch SFT，低分模型不得省略。
4. **最终确认**：所有训练 artifact 冻结后，一次性在 confirmation roots 上运行两臂、
   全部 seed、固定决策诊断与闭环执行。生成器会在初始数据准备时物化
   confirmation 私有 artifact，因此这里的隔离是事前协议与执行流程保证，不是操作系统
   强制密封。六个 checkpoint 冻结前不得阅读其私有内容、导出评估输入或用其修改
   prompt/recipe；最终六个真实 checkpoint 必须由正式 registry 现场核验。因而本结果只称
   “J8 训练/选择未使用的 confirmation”，不称“人类未见”或“密码学防解盲”。

## 6. 闭环执行与指标

每一步用当前真实 RGB 重新取得 observed JEPA latent，保留从 Q0 至当前的全部真实
latent-action history，重算五个 one-step 分支，选择并在 gold hidden-rule 环境中执行一个
动作。成功只由公开任务目标在注册 action cap 内是否完成决定；候选规则不会替代真实环境规则。
环境 adapter 不可直接返回模型可见文字或 latent：公开任务文字与 support/Q0 来自冻结数据
artifact，后续环境仅返回真实 RGB PNG 及内容哈希，再由 runner 使用注册预处理和 encoder
现场编码。这避免环境层无意把规则文本或任意特征注入策略。
正式 runner 还会用三个注册 PNG 逐元素校准现场 encoder 与 latent cache；环境 reset 必须
返回初始 Q0 RGB/hash，并在执行第一步前证明其编码与注册 Q0 latent 完全一致。
这套机制核对的是申报 encoder、cache 与现场编码的一致性；对服务器任意可替换
factory 是否诚实加载指定 V-JEPA 权重，仍依赖执行环境的受控 loader 和现场
checkpoint/source attestation。该外部信任边界必须在结果中声明；不可把“自报身份一致”
误写为“参考代码独立证明了 V-JEPA 权重身份”。

唯一主指标是 `root_macro_closed_loop_task_success`，唯一主比较是：

```text
predicted_branches - current_repeat
```

同一 root 内先平均四规则、两个任务和三个配对训练 seed，再跨 confirmation roots 汇总；
以 root 做配对 bootstrap。决策、episode 和训练 seed 都不是独立样本。

关键次指标包括固定 decision panel 的 next-action exact、MOVE/INTERACT 分层、两任务成功、
action regret、墙碰撞、无效互动、逐 seed 结果和五动作混淆。

## 7. 两个机制控制

机制控制只在固定 confirmation decision panel 上运行，不扩成额外闭环实验：

- `action_shuffled`：同一决策内将五个分支 latent 在动作名之间按冻结 permutation 错配；
- `cross_rule_history`：保持 root、任务、query 当前状态和 gold 不变，换入配置指定的另一规则
  support history；predicted arm 随 donor history 重算分支。

参考代码还报告一个辅助输入诊断：把**训练后的 predicted checkpoint**的五个 branch 都替换
成当前 latent。它记为 `predicted_checkpoint_current_repeat_input`，不能与“从头按
`current_repeat` 输入训练的正式对照模型”混为一谈，也不进入唯一主比较。

它们不进入训练或选择。正常 predicted arm 优于 current-repeat 且在 action-shuffle 后下降，
才更支持策略使用了“动作—预测后果”的对应关系；cross-rule-history 用于检查支持历史中的
隐藏规则是否影响选择。

## 8. 无性能门与无效条件

裸测接近随机、训练无提升、predicted 低于 current-repeat、控制不下降、某 seed 很差或 CI
跨零，都是有效结果，必须完整训练与确认；CI 跨零不能解释成等价。

只有数据/split/身份错绑、不可解或非唯一 gold、query history 缺失或偷看未来、私有信息
泄漏、两臂除分支值外不配对、使用错误 action/state/history 生成分支、冻结模块被更新、
训练范围越界、非有限计算、固定分母缺失或按结果挑 seed 等问题才需要修复后补齐原协议。

## 9. 结论边界

正结果最多支持：在固定合成 SwitchDoor、五动作、one-step imagination 和短程闭环重规划下，
冻结 J2f 的 predicted latent 为一个监督训练的 projector+LoRA 策略提供了超过当前 latent
重复对照的行动信息。

本轮不证明长期规划、通用世界模型、JEPA 优于 RGB、无监督策略学习、未知 DSL/开放程序
归纳、EM/BoLT 或 ARC-AGI-3 能力。负结果也不能单独证明 predictor 没有信息，因为瓶颈仍
可能位于 projector、policy SFT、目标表达或 one-step horizon。
