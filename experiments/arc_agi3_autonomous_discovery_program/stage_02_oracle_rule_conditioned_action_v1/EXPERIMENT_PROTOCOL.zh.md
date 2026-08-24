# Stage 2 实验协议：Oracle typed rule 条件下的视觉动作

状态：**事前注册；尚无本实验服务器结果。**

本文件是唯一人类可读科学协议，`config/experiment.json` 是唯一机器可读科学事实源。
配置中的规模、seed、模型身份、训练超参数、动作顺序、聚合、bootstrap 和结果状态不得
在查看 confirmation 后修改。本文只解释这些字段为什么存在，不建立第二套数值合同。

## 1. 唯一问题

> 在 fresh、成对的 SwitchDoor roots 上，一个冻结视觉 encoder 与冻结语言模型 base 的
> learned action policy，能否在公开 GoalSpec 指定的任务中，使用完整真实因果历史与 oracle
> typed transition rule 选择正确下一动作，并在只改变一个规则字段时产生方向正确的配对
> 动作变化？

本阶段把“读出规则”和“使用规则”拆开。规则由 oracle 直接提供，因此正结果只能资格化
规则到动作的接口；负结果也不能归咎于 Stage 1B reader。

## 2. 范围与系统边界

模型路径是：真实 RGB 经冻结 V-JEPA 编码，learned projector 将每帧转换为 soft tokens，
冻结 Qwen base 上的语言 LoRA 对注册动作候选计算条件似然。当前帧、此前真实帧、已执行
动作、事实状态、事件顺序、TransitionRule 与 GoalSpec 共同进入动作策略。

本轮明确不包含：learned rule discovery、Stage 1B reader、predicted-latent branch、
Predictor、Value/RL、test-time weight update、开放规则 DSL 或 ARC-AGI-3 正式评测。模型
不会先预测动作后果；本实验也不能声称规则已反作用到世界模型预测。

## 3. 四个直接决策面板

每个 base root 派生配置注册的固定数量决策记录，四个面板承担不同的可证伪职责：

- `mapping_direct` 是主面板。一个 pair 的当前图像、完整历史、GoalSpec 和其他规则字段
  完全相同，只改变 `switch_mapping`。两个 endpoint 都必须有唯一最优动作，且动作不同。
- `response_direct` 是强制的受控机制面板。它构造相同可见 prefix，并用公开目标要求精确
  的交互进度，使 `open_only` 与 `toggle` 的正确下一动作不同。它回答 response 字段能否
  直接控制动作，不把自然布局中缺少即时分叉误判为模型失败。
- `history_direct` 保持当前图像、规则与目标相同，只改变此前真实交互进度；它检验模型
  是否使用因果历史，而不只是当前帧和规则文本。
- `neutral_specificity` 只改变当前决策无关的一个规则字段，两个 endpoint 应保持同一唯一
  最优动作；它排除看到规则 token 就任意翻转动作的伪机制。

直接面板的最优动作标签由配置指定的唯一 physics source 与 exact planner 生成。训练损失
对完整最优动作集合的概率质量求 marginal；正式预测仍按注册候选顺序与 tie-break 产生
一个动作。每个 formal cell 必须写出全部注册行；可明确写入的模型级格式错误或非有限输出
以 `MODEL_FAILURE` 保留在固定分母并记错，而整行、cell 或基础设施结果缺失会使执行合同失效。

## 4. 自然 response 闭环

`response_episode` 是独立于直接 probe 的操作性支持。模型每次只选择一个动作；环境始终
按该 episode 的 gold rule 执行，写入唯一真实 successor observation 和 factual status，随后
模型基于扩展后的真实历史重新规划。任何想象结果都不能写进历史。

同一场景分别向策略提供正确规则和 response 字段翻转的配对规则，但两种条件下环境物理
均保持 gold rule。比较正确规则与错误规则下的 action regret、完成情况和失败轨迹，检验
规则使用是否能在多步真实反馈中持续影响行为。直接 probe 通过而闭环失败是独立结果，
不能用一个面板替代另一个。

该闭环面板只评估配置登记的 `qwen_full` 三个 seed；其余 recipe 的职责是直接决策因果控制，
不扩展成未注册的 rollout arms。

## 5. 模型真正收到什么、输出什么

公开输入严格采用 `public_input` 白名单：

- 当前真实 RGB observation；
- 从 episode 起点开始的完整真实因果历史，即此前 observation、已执行 action、真实
  factual status 与 event order；
- 只有语义字段的 `TransitionRule`，不含内部组合编号；
- 独立的公开 `GoalSpec`；
- 配置注册的候选动作文本。

RGB 预处理、encoder identity、latent shape、soft-token 数和最大历史预算只以配置为准。
路径名、缓存 key 或序列化字段不得把 root、panel、pair、split、坐标、symbolic state、私有
交互计数、gold action、oracle plan/cost、未来 observation 或 scorer metadata 暴露给模型。

正式输出不是自由生成文本，而是对全部注册动作候选计算 length-normalized conditional
log likelihood，选择一个 canonical action。Raw candidate scores、完整 optimal-set probability
mass 和无效状态必须保留，不能只保存最终字符串。

## 6. 数据、独立单位与信息隔离

独立实验单位是规则、历史、decision、episode、recipe 和训练 seed 派生之前的 base root。
所有派生 endpoint 与多 seed 结果都是 root 内重复测量，不能展开成额外独立样本。
每 root 的 16 个 panel records 中有 12 个唯一公开输入；`mapping_direct` 与
`neutral_specificity` 有意复用四个 factor corners，以不同配对关系检验 flip 与 non-flip。
这些复用项始终按 root 内重复测量处理。

数据按配置分为 preflight、train、dev 和 confirmation：

- preflight 只检查可解性、配对、防泄漏和有限计算；
- train 只拟合模型；
- dev 只做一次固定的 confirmation 前执行演练，不选择 epoch、seed、prompt 或 recipe；
- confirmation 只有在全部注册 checkpoint、prompt、inference/scoring code 与 registry 冻结后
  才生成和暴露，并只正式执行一次。

完整 root、其 bundled layout semantic orbit 与完全相同的 rendered frame bytes 只能属于一个
split。配对 endpoint 必须共享配置要求共享的精确 prefix bytes；所有 blocking、随机顺序和
bootstrap RNG 使用配置登记的域。审计失败属于合同错误，不得通过删 root、补样本或重抽
confirmation 修复。

目标门颜色、规则因子与 gold `INTERACT`-versus-`MOVE` 二类采用配置登记的平衡 blocking；
D4 朝向和 barrier topology 是 split 内随机 nuisance coverage，并用 bundled D4 orbit 排除防泄漏，不宣称为
显式配额 block，也不把它们当独立样本。

## 7. 模型、训练与 21 个 checkpoint

正式 registry 是配置中的全部 recipe 与全部 training seed 的笛卡尔积，共 21 个 checkpoint。
每个 Qwen recipe 使用同一冻结 V-JEPA、同一冻结 Qwen base/embedding/lm head、同一 projector
与语言 LoRA 结构；在同一 seed 内，各 Qwen recipe 从 byte-identical 的 trainable 初始化开始，
之后只改变 recipe 注册的输入处理。`history_blind` 只保留当前真实帧，不保留历史占位符、
事件数量、动作或状态，避免用序列长度反推出 `history_direct` 的交互进度。

`qwen_full` 是主模型；rule-blind、rule-shuffled、history-blind 与 visual-blind 分别检验规则、
配对语义、历史和视觉依赖；固定 held-out composition recipe 只作次要组合诊断。
`compact_full` 是 learned achievability 参考，用来区分任务/表示是否可学与 Qwen 接口是否
失败，不能替代 Qwen 获得 Stage 2 资格。

全部 checkpoint 使用配置登记的固定 epoch、optimizer、batch 语义和 optimal-set marginal
loss。Dev 不做选择，formal 无 early stopping。某个 seed 或 arm 低分、collapse 或输出失败
是结果，不得取消其余训练或评估。

## 8. 主要判据与支持证据

主 estimand 是 confirmation `mapping_direct` 上 `qwen_full` 相对 `qwen_rule_blind` 的配对
root-macro joint exact 差：每条 mapping edge 只有两个 endpoint 均正确才算 joint exact，先在
root 内聚合，再配对同 seed index，并按 root-first bootstrap 给出不确定性。Seeds、endpoint、
动作步和 records 均不是独立样本。

主结果必须与以下注册支持一起解释：response 字段的直接 joint exact、history-direct 与
history-blind 对比、neutral non-flip、视觉控制、rule-shuffled 控制、正确/翻转 response rule
的自然 episode regret、五动作 confusion、optimal-set probability mass 和逐 seed root-first
结果。不得只报告最有利的一个面板或平均 accuracy。

固定 C3 composition challenge 必须完整报告，但其角色严格为 `DIAGNOSTIC`：它帮助判断组合
泛化，不参与 Stage 2 自动状态，也不能阻断或替代本阶段资格判定。

## 9. 结果状态与解释优先级

最终状态只能由 `config/experiment.json` 登记的 CI 规则和有序状态表自动生成，operator 不得
手选。所有 qualifying contrast 均采用同一事前方向规则：95% 配对 root-first CI 下界严格
大于 0 为 `PASS`，上界小于等于 0 为 `FAIL`，跨越 0 为 `INDETERMINATE`。具体正方向分别是：

- `qwen_full - qwen_rule_blind` 的 mapping 与 response joint exact；
- `qwen_full - qwen_history_blind`、`qwen_full - qwen_visual_blind` 与
  `qwen_full - qwen_rule_shuffled`；
- neutral-specificity non-flip 减 mapping non-flip；
- response-flipped supplied rule 的 regret 减 correct-rule regret。

`compact_full - qwen_rule_blind` 使用相同方向规则，但只在主 mapping 失败时区分 Qwen 接口
失败和一般 action-interface 阴性。C3 composition 不进入任何 CI 状态规则。

自动优先级如下；第一条匹配即停止：

1. 任一注册 validity check、四 split 精确分母、freeze 身份或 protocol-deviation 合同不成立，
   `CONTRACT_INVALID`；
2. 主 mapping 为 `INDETERMINATE`，`VALID_INCONCLUSIVE`；
3. 主 mapping 为 `FAIL` 且 compact 为 `PASS`，
   `VALID_QWEN_INTERFACE_FAILURE_COMPACT_POSITIVE`；主 mapping 与 compact 均为 `FAIL`，
   `VALID_NEGATIVE_ACTION_INTERFACE`；其余主 mapping `FAIL`，
   `VALID_RULE_IGNORED_OR_SHORTCUT`；
4. 主 mapping 为 `PASS` 后，依次检查 response、history/visual、correct-rule alignment
   （不解释为组合语义）/specificity 与 natural rollout：明确失败分别映射到 mapping-only、
   模态瓶颈、rule shortcut、direct-only rollout 状态；任一对应 CI 不确定则为
   `VALID_INCONCLUSIVE`；
5. 只有七项 qualifying criteria 全部 `PASS` 才为
   `QUALIFIED_STAGE2_DIRECT_RULE_ACTION`。

各状态表达的诊断含义如下；它们不是跳过完整评估的 early gate：

| 状态 | 诊断含义 |
|---|---|
| `CONTRACT_INVALID` | 科学有效性或正式身份合同已破坏 |
| `VALID_RULE_IGNORED_OR_SHORTCUT` | assay 有效，但 Qwen 未呈现匹配规则效应，或控制签名显示非语义捷径 |
| `VALID_QWEN_INTERFACE_FAILURE_COMPACT_POSITIVE` | compact learned 参考呈阳性，而 Qwen 接口未建立所需能力 |
| `VALID_MAPPING_ONLY_RESPONSE_FAILURE` | mapping 证据成立，但 response 直接机制证据失败 |
| `VALID_HISTORY_OR_VISUAL_BOTTLENECK` | 规则效应不能与注册的历史或视觉依赖共同成立 |
| `VALID_DECISION_ONLY_ROLLOUT_FAILURE` | 直接决策证据成立，但自然真实反馈闭环失败 |
| `VALID_NEGATIVE_ACTION_INTERFACE` | assay 有效，且无更专门诊断能解释的一般规则到动作阴性 |
| `VALID_INCONCLUSIVE` | 实验有效，但注册不确定性或支持证据不足以确定方向 |
| `QUALIFIED_STAGE2_DIRECT_RULE_ACTION` | 主证据与全部强制支持共同满足本阶段最高声明 |

本协议不额外发明绝对 accuracy 硬门。直接面板的可解性、唯一标签与分叉已由数据合同
fail-closed 检查，因此不存在一个在模型结果阶段才触发的独立 assay-headroom 状态。报告必须
同时保存配置规则、每项原始 estimate/CI、自动判定轨迹和首个匹配状态，不能只给状态名。

## 10. 科学不可改项与工程可适配项

不可静默改变：唯一问题与声明边界；physics/renderer/rule/action schema；公开输入白名单与
因果时间边界；root 单位、四个直接面板、自然 episode 配对、splits 与隔离；全部 recipes、
seeds、paired initialization、训练选择规则与 registry；gold-rule 环境执行；主 estimand、完整
分母、root-first bootstrap、状态机和 confirmation freeze 时序。

服务器可以适配：兼容的 Python/CUDA/PyTorch/Transformers/PEFT 与模型 loader；单卡或多卡、
sharding、gradient accumulation、attention backend、launcher、容器和 scheduler；cache、日志、
checkpoint 与 artifact 路径；以及不改变输入语义、样本顺序语义、模型状态和评分的性能
实现。工程适配必须记录；若变化会改变科学问题，则登记 protocol deviation，而不是假装
仍是同一实验。

## 11. 停止条件

只有配置列出的有效性威胁或不可恢复基础设施故障可以暂停。数据不可解、非判别、泄漏、
split overlap、身份错误、配对/分母破坏和无法表示为注册模型失败的非有限计算必须 fail
closed。低准确率、某个 control 反向、训练 collapse、运行慢或服务器路径不同都不是跳过
其余 arms 的理由。

若上述合法停止发生在 21 个 checkpoint 或完整 confirmation score 产生之前，仍用唯一
`STAGE2_SERVER_REPORT.md` 回传 `EARLY_INVALID`：保留当时已经完成的无重复 checkpoint 子集，
将两个正式 score 明确写为 `NOT_AVAILABLE`，列明停止阶段、注册原因和未完成工作，并只索引
当时确实存在且可逐文件核验的工件。自动状态固定由 state priority 的首条合同规则产生为
`CONTRACT_INVALID`，claims 为空；未运行的 cell、decision 或 episode 不是模型负结果。

## 12. 允许与禁止的结论

最高允许结论是：在公开 GoalSpec 指定的注册合成 SwitchDoor 任务上，一个冻结-base
learned policy 能因果使用正确 typed rule 与真实视觉因果历史，改善下一动作选择，并在匹配
规则变化下产生正确动作变化。本设计没有 goal-blind 或 goal-only twin，因此不单独声称已经
因果识别模型对 GoalSpec 的使用。

即使最高状态通过，本轮也不能说明模型发现了规则、能处理未知机制、将规则反作用到
Predictor 的后果预测、JEPA 是必要组件、能泛化到开放 DSL，或已具备 ARC-AGI-3 自主发现
能力。Stage 2 是后续替换规则来源和接入规则条件世界模型的动作接口证据，不是完整闭环。

## 13. 原始工件与单 Markdown 回传

服务器保留 materialized roots/records、RGB 与 latent receipts、训练日志、21 个 checkpoint、
registry freeze receipt、逐候选 scores、逐 decision rows、完整 episode traces、root aggregates、
bootstrap payload、runtime ledger 和 canonical score payload。最终只传回
`STAGE2_SERVER_REPORT.md`，按 `SERVER_RETURN_TEMPLATE.zh.md` 同时给出正文、唯一
`canonical_result_json` 机器块以及服务器工件路径和 SHA-256。该 Markdown 足以做阶段决策，
但不冒充 raw artifacts 已被传回。服务器 report renderer 会从 score 登记的 raw receipts
重放 registry/exposure execution identity 检查并确定性复算一次；收到 Markdown 的本地端仍未
取得 raw bytes，不能声称做了第二次独立重评分。

正式报告必须逐一覆盖配置登记的 validity check IDs，并为 preflight/train/dev/confirmation
分别核对精确 roots、decision records 与 episode scenarios。Checkpoint 表必须是恰好 7 recipes
乘 3 seeds 的完整网格；只有第 11 节定义的 `EARLY_INVALID` 合法停止允许已完成子集。
Artifact index 绑定服务器实际存在的工件并在生成报告时重算 bytes/SHA-256，不要求也不允许
报告文件在自身内容中预写自己的 SHA-256。

Supported claims 不接受 operator 自由文本：除自动状态为
`QUALIFIED_STAGE2_DIRECT_RULE_ACTION` 时引用 `scope.highest_claim` 外，其余状态一律为空。
Operator 仍可写一句结论和下一步，但二者在正文与机器块中都必须标为
`operator_prose_not_used_for_adjudication`，不能改变自动状态或 claim boundary。
