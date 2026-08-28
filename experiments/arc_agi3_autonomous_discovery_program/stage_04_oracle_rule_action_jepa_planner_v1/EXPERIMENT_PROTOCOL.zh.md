# Stage 4 实验协议：Oracle Rule-Conditioned Action-JEPA Functional Bridge

状态：**事前设计已冻结；尚无本实验正式结果。**

协议 ID 与全部精确事实以 `config/experiment.json` 为唯一机器科学事实源。本文解释研究逻辑，不建立
第二套数字合同；若文档、代码与配置不一致，必须停止并修正，不能绕过配置继续运行。

## 1. 唯一研究问题

> 在 fresh SwitchDoor canonical topology orbits 上，正确的 oracle typed rule 能否原生条件化一个单步
> action-conditioned V-JEPA-latent predictor，使规则变化产生正确的 successor latent，并通过冻结、
> latent-only 的 StateValue 与 one-action-replan planner 产生正确的第一步功能动作？

主因果对比是 `oracle_rule_jepa - rule_blind_jepa`。两臂只允许 supplied rule condition 不同；同一 seed
内使用配对初始化、数据、batch order、训练预算、encoder、Value、planner 与 scorer。

本实验承接此前“真实 V-JEPA latent 可支持局部 action-conditioned prediction，但全局 additive rule
adapter 不足”的证据边界，因此复用冻结 encoder 身份与小型 transformer recipe，不复用旧 renderer、
旧 rule schema 或不匹配 population 下的 predictor 权重。

## 2. 系统边界与受训模块

真实当前 RGB 经登记的冻结 V-JEPA encoder 得到空间 latent。Predictor 接收且只接收当前 latent、一个
候选动作和 typed rule condition，输出 train-only RMS 归一化空间中的 latent residual；训练 target 是
真实下一帧的冻结 V-JEPA latent，target branch stop-gradient。输出 head 按配置零初始化，避免把未训练的
全局 offset 冒充规则条件世界模型。Action/rule embeddings 先联合映射成一个 condition，再按配置广播加到
49 个 spatial tokens 后进入小型 Transformer；本协议不把它描述成独立 condition tokens。

Encoder 的 factory kwargs、单帧 RGB 转换、resize/interpolation、center crop、unit-float conversion、
normalization、native grid 与 7×7 adaptive-average pooling 全部登记在唯一配置中。正式 cache 要求 V-JEPA
checkpoint SHA、source commit 和 tracked model source tree 一致；服务器薄 adapter 可以适配 API/batch，
但 cache 当时的 adapter 源码 hash 必须写入每个 latent receipt，并与 freeze code registry 一致。

每个 seed 还训练一个 StateValue，但它只在去重后的真实 successor latent 上拟合配置定义的
rule-independent robust potential：`gamma ** max(distance_same, distance_cross)`。同一可见 successor 因而只有
一个 target，不会因隐藏规则产生冲突标签。
Value 不接收 rule、action、WorldState、坐标、root 或 predicted training rows；训练完成后冻结，并在同一
seed 的 full/blind predictors 之间共享。它只是把 latent prediction 读成动作的固定测量桥，不是本阶段的
独立能力主张。

冻结 V-JEPA encoder、exact engine、planner 与 scorer 不训练。本轮没有 LLM/Reader、规则 discovery、
history encoder、pixel decoder、semantic auxiliary loss、RL、joint planner loss、test-time update 或
recursive latent rollout。

## 3. Population、独立单位与 split 隔离

独立统计单位是 `canonical_single_level_topology_orbit`。从登记生成流取得 fresh L1/L2/L3 orbits，并排除
先前协议已使用的登记前缀；每个 canonical orbit 只能属于一个 split。完全相同 RGB bytes 也不得跨 split
出现。生成、split assignment 与 visual transform 使用彼此分离的登记 seed。

每个 root 的两种 D4 visual twins、两个 mappings、五个 candidate actions、三个训练 seed、两个 arms 及
所有 transition rows 均为 root 内重复测量，不增加独立 `n`。D4 orbit members 是 nuisance repeats，不可
按图像行数做 bootstrap。精确 root/level 分配与固定 transition 分母见配置。

Confirmation roots 的 red/blue 两个 switch states 都必须在两种 mapping 下存在唯一最优第一动作，且两个
动作不同。该资格只由 exact
engine 在模型调用前判定，不按任何 learned outcome、置信度或效应大小筛选或替换 root。

## 4. 固定 causal cube

每个 root 生成配置登记的固定 60-row paired cube：

- core：两个 switch contexts × 两种 mappings × 两个 visual twins × 五个 actions；
- neutral satellites：off-switch 与 already-open switch 的交互；
- state satellites：goal-relevant red-door approach 在 closed/open 状态下的 pass/block；
- transition kinds 覆盖 floor pass、wall block、closed-door block、open-door pass、rule-sensitive
  interact 与两类 neutral interact。

一对 rule twins 的 WorldSpec、WorldState、当前 RGB bytes、candidate action、action set 与 goal 必须完全
相同，只有 supplied typed rule 改变。Informative twins 的 gold successor 必须随规则翻转；neutral twins
的 gold successor 必须不变。所有五动作 counterfactual target 均由 exact engine 生成，但 gold successor、
gold action、future frame、private state、context/pair/split 标识不得进入 predictor 或 Value 输入。

## 5. 两个 learned arms 与参考项

`oracle_rule_jepa` 使用该 row 的 `same_color` 或 `cross_color` condition。`rule_blind_jepa` 使用独立但
等容量的 `blind_constant` embedding id；不能删除 embedding、用零维输入或改变 architecture。两臂在
同一 seed 内从相同非规则参数初始化并使用相同 batch order 与 optimizer budget，固定保存末 epoch，
不得按 validation 或 confirmation 选择 seed/epoch。

下列只是不训练的解释参考，不是额外 learned arms：

- `copy_current`：检验残差恒零基线；
- mean-pooled input-matched 1-NN residual：只能用 train roots，检索键仍限于当前 latent、action、rule；
- `real_next_latent_value_ceiling`：用真实 successor latent 检验 frozen Value/readout 的可达上限；
- `exact_engine_reference`：只提供 gold/资格/评分，不进入模型或 planner inference。

不得把旧 predictor、symbolic semantic predictor、private-state oracle 或 exact successor 加成新的正式臂。

## 6. 训练合同

按配置完成三个 predictor/Value lineages：每个 seed 一个共享 Value，两个配对 predictor，共 3 个 Value
jobs 与 6 个 predictor jobs。Predictor 与 Value 都只用 train split；latent-residual RMS 仅纳入“缓存
float16 next-current 至少一个元素严格非零”的 train row，每个纳入行的全部 49×768 个元素（包括其中的
零元素）共同进入平方和与元素分母。Value 每 epoch 对 unique real successor frames 做一个登记的自然乱序 pass；
validation 是固定 rehearsal，不做 model/hyperparameter/threshold 选择；reserved smoke 只验证真实
encoder 与有限 forward/backward 接口，不参与任何性能结论。

Predictor 采样按配置对 root × mapping × transition kind 平衡；同一 root 的重复 rows 不能被当成独立样本扩张
统计量。Optimizer、epoch、batch、learning rate、weight decay、gradient clipping、loss 与 checkpoint
规则均以配置为准。没有 best seed、best epoch 或性能 early stop。模型输出失败是结果；基础设施异常不是
预测错误，需在同一 binding 下补齐。

训练期间 encoder 与 target branch 必须保持冻结。Full/blind 除 rule id 外若有任何数据、初始化、更新
次数或 batch-order 差异，配对对比失效。

## 7. Planner 与信息防火墙

每个 decision cell，planner 按登记顺序枚举全部五个 actions。每个 action 必须产生一次 predictor receipt，
其 predicted successor latent 由同 seed 的冻结 StateValue 独立评分；选择最高分，平分按登记 action order
决定。正式 evaluation 是离线 first-action estimand：只记录“将执行的第一动作”并与 gold 比较，不声称已
真实 step/reobserve。本阶段也不把 predicted latent 递归作为下一步输入。

Planner 不得调用 exact successor、gold action、oracle distance、private WorldState 或 symbolic effect；也
不得因某动作看似无效而省略 predictor call。Exact engine 只可用于 root qualification、data generation、
gold successor 和离线 scoring。任何旁路都属于有效性失败，而不是“更强 baseline”。

## 8. 主 estimand 与 root-first 分析

对 confirmation root `r`、seed `s`、arm `a`，主量 `A(r,s,a)` 是 red/blue 两个 switch states × 两
mappings × 两 visual twins 的 8 个 decision cells 的 mean first-action accuracy。任一 model failure、遗漏候选
或错误动作在对应 cell 计 0。8-cell strict joint exact 作为高门槛支持项，不作为主 estimand；每个 cell
仍必须保留五个候选 predictor receipts。

先在每个 root 内平均三个 seeds，再形成配对差：

```text
D(r) = mean_seed A(r, seed, oracle_rule_jepa)
     - mean_seed A(r, seed, rule_blind_jepa)
```

主 estimate 是 roots 上 `D(r)` 的均值；95% paired percentile bootstrap 只重采样 canonical roots，draws、
seed 与方向以配置为准。不能重采样 rows、visual twins、mappings、actions 或 seeds 来虚增 `n`。主分母
固定，注册 model-output failure 计错；缺失或重复 output row 使 execution binding 无效。

## 9. 强制机制证据

主动作差必须与配置登记的七项 support 一起报告：

1. `decoder_free_bidirectional_rule_twin_assignment`：在不训练 decoder 的情况下，full predictor 对
   informative rule twins 的两个预测应分别匹配各自真实 future latent，而不是交换或共同 collapse；
2. `strict_eight_cell_joint_first_action_exact`：同时报告每个 root/seed 的全部 8 cells 是否共同正确；
3. `absolute_successor_prediction_vs_rule_blind_and_copy_current`：在固定 30 个 rule-pair rows/root 上报告
   train-residual-RMS 归一化的正确 target nRMSE，并以 root-first paired CI 检查 full 是否优于 blind 与
   copy-current；1-NN 的 decision-cell nRMSE 作为不训练参考；
4. `informative_to_neutral_rule_contrast_selectivity`：规则条件造成的预测差异应集中在规则敏感 transitions，
   显著大于 neutral twins 的伪差异；
5. `five_action_successor_class_assignment_noncollapse`：每个 predicted action latent 必须比任一不同的真实
   successor 等价类更接近自己的真实 successor 类；这直接检查 latent，而不是用五个 Value scores 的方差
   代替，也会拒绝共同 collapse 或错误固定置换；
6. `open_closed_state_donor_assignment`：在共享 action 的 open/closed state twins 上，预测应匹配正确状态的
   future latent，排除只按 action/rule 检索 donor；
7. `real_next_latent_value_ceiling`：用真实 next latents 替代 predictions 时，冻结 Value/planner 必须具有
   足够 action readout headroom。

这些诊断必须完整报告。只有配置中明确带 threshold 的项目参与 promotion；strict 8-cell joint 是强制报告的
高门槛描述量，没有临时发明的通过阈值。Promotion rules 只解释是否值得把本桥接入下一阶段，不是运行
有效性门，也不能触发提前停止。

## 10. Confirmation 时序与一次性政策

Train、validation 与 reserved smoke 在 confirmation 暴露前完成。科学 config、encoder identity、实际
implementation、predictor/Value final checkpoints、planner、scorer 与 checkpoint registry 全部绑定到
freeze receipt 后，才允许 materialize/cache confirmation。Confirmation 只正式执行一次；不得查看后
retune、换 root、换阈值、换 checkpoint、改 scorer，或只重跑低分 cells。

纯基础设施中断可在完全相同 binding 下恢复并只补齐缺失工件，必须记录原因和 identity。已有完整工件
若内容不同不得覆盖；需要改变科学实现时，应建立新协议版本而不是继续沿用本协议 ID。

## 11. 有效性失败与结果状态

配置 `validity_fail_closed` 中任一威胁都会使执行状态成为
`INVALID_EXECUTION_CONTRACT`：包括 twins 不再同输入、future/effect 泄漏、split overlap、两臂不再配对、
encoder/target 可训练、Value 泄漏、planner exact bypass、固定行缺失或 confirmation 早于 freeze。

低准确率、负主差、collapse，以及已记录的服务器 CUDA/依赖/路径/batch/GPU 拓扑适配不是有效性失败，
必须完成固定分母并作为结果解释。基础设施尚未完成时不得运行正式 score 或生成 result capsule；只转达
一个明确标为“非实验结果”的结构化 execution status，不能伪装为模型阴性。

此隔离是公开、可复现的 procedural freeze，不是 blinded holdout：config 中的 seeds 与 root 生成逻辑并不
保密。它防止根据正式分数事后改实现或选择性重跑，但不声称执行者事前无法恢复 confirmation roots。

完整有效执行的自动结果状态只能来自配置登记集合：

| 状态 | 允许解释 |
|---|---|
| `INDETERMINATE_READOUT_BOTTLENECK` | real-next ceiling/readout 不足，只说明动作 bridge 暂不可裁决；直接 latent supports 仍按原值报告 |
| `VALID_NEGATIVE_FULL_APPROX_BLIND` | 未同时建立登记的动作与 predictor 证据；不能解释为两臂等价 |
| `LATENT_POSITIVE_ACTION_NEGATIVE_BRIDGE_BOTTLENECK` | 六条 predictor-side promotion 全部通过但第一动作未改善，才可定位到 Value/planner bridge |
| `ACTION_POSITIVE_LATENT_NEGATIVE_SHORTCUT` | 动作改善但 decoder-free rule-assignment 核心证据不成立，不能归因于 JEPA prediction |
| `CORE_POSITIVE_PROMOTION_SUPPORT_INCOMPLETE` | 动作与 decoder-free rule-assignment 核心对比均为正，但至少一个其余 promotion support 未通过 |
| `QUALIFIED_ORACLE_RULE_JEPA_BRIDGE` | 七项 support 已完整报告，且全部配置登记的 promotion rules 通过 |

结果状态必须由 scorer 生成，不能由 operator 手选。达到 promotion rules 也只是进入下一主实验的资格，
不是对本实验外能力的统计证明。

## 12. 声明边界

最高允许声明是：在登记的 deterministic、fully observed、two-rule SwitchDoor topology population 上，
oracle typed rule 可以条件化一个单步 V-JEPA-latent predictor，并经冻结 latent Value bridge 改善匹配的
第一步功能动作。

本实验不能说明 V-JEPA encoder 在本阶段被训练或优于其他表示；不能说明 LLM 能读出、生成或修正规则；
不能说明系统使用历史、执行开放规则发现、递归想象、在线世界模型学习；不能外推到一般 ARC-AGI-3
能力，也不能声称 learned dynamics 优于 exact dynamics。负结果同样只定位于本协议的 predictor/bridge
接口，不能单独否定 JEPA 思路。

## 13. 原始工件与有限回传

服务器保留 roots、RGB、latents、causal-cube rows、训练 logs、全部 checkpoints、逐候选 predictions、
planner receipts、Value scores、root aggregates、bootstrap payload、freeze/execution receipts 与 runtime
journal。正式 evaluation 生成绑定 raw SHA、confirmation manifests/latents 与 freeze SHA 的 execution
receipt；Scorer 随后核对固定分母、完整 root/seed/arm/cell roster、五候选 receipts、artifact binding 与
登记分析，只生成一个不含样本级数据的
`stage4_result_capsule.json`。

四个 split 的 canonical root-manifest SHA 与 transition-semantic SHA 已在唯一配置中预先登记；后者覆盖
row/root/cell、action/mapping、current/next state、raw RGB SHA、gold、distances 与 pair/informative 语义，
但排除可能随 zlib 改变的 PNG-compressed frame ID。每个 materialized PNG 必须同时通过自身 content hash
与 decoded RGB SHA 检查。`full-cubes` audit 由 root registry、exact engine 与 renderer 独立重算这些登记
身份，因此 post-freeze receipt 不能自报替换真值，等价 PNG 压缩差异也不是科学失败。

外部只转达完整 canonical capsule 和其 SHA-256。Capsule 是服务器内部执行与复核的聚合摘要；在没有
raw bytes 的前提下，接收端不能声称完成本地独立重放或重评分。字段、禁项和失败语义见
`RESULT_CAPSULE.zh.md`。
