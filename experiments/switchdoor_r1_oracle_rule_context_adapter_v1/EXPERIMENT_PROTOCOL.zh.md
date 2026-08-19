# SwitchDoor R1 Oracle Rule-Conditioned Context Adapter 实验协议

> 状态：预注册参考实现，尚未产生服务器模型结果。
> 协议 ID：`switchdoor-r1-oracle-rule-context-adapter-v1`。
> 机器事实源：`config/experiment.json`。文档与实现不一致时必须停止，不能择一执行。

## 1. 唯一研究问题

在冻结 JEPA encoder 与三个注册 J2f Predictor lineage 的前提下，把正确的两字段
SwitchDoor 动力学规则编译成固定 code，并只训练一个 4384 参数的 context-native
Adapter，能否使同一公开状态、同一动作的预测后继随规则发生正确、双向、跨新 root
稳定的变化？

```text
oracle rule -> deterministic factorized code -> delta history_context
            -> frozen Predictor -> rule-consistent successor
```

若 R1 不成立，Rule Reader 即使读对规则也没有合格的输出接口；若 R1 成立，也只证明
固定四规则 DSL 的 oracle 输出桥可用，不证明 Reader、历史推理或开放规则发现。

## 2. 现有证据与并行任务边界

J2/J3 与 pre-LLM 只提供窄背景：冻结视觉 latent、短历史和固定四规则 DSL 之间存在可
读取的关系，J2f Predictor 可产生 action-conditioned candidate successor。它们不等于
“任意新规则可注入 Predictor”。

现有 J5A 继续作为并行证据收口：若缺原始 J4C report/payload parity，它是未完成而非
负结果；selected structured rule、direct RGB 和 operational execution 必须分开报告。
J5A 影响后续 Reader 路线，但不阻塞 Oracle R1，也不能替代 R1。

J6/J8/V4 的参考接口或本地代码不作为 R1 的服务器表现证据。截图、人工转述和 smoke
也不能替代绑定的 checkpoint、逐 root 原始行与正式报告。

## 3. E0：Rule API 与可识别性先行

### 3.1 四条规则

`TransitionRule` 只有两个字段：

```text
switch_to_door     identity / swap
repeat_interaction idempotent_open / toggle
```

四条规则是二者的完整笛卡尔积 `C0..C3`。switch/door 均按公开初始场景中的 reading
order 绑定 `slot_0/slot_1`；两类实体使用同一个空间基准。可见 palette 严格复用上游
salient renderer 的 `red/blue` 两个注册标签：identity 为 `[red, blue]`，swap 为
`[blue, red]`。它只改变颜色落在哪个空间 slot，不改变 slot 本身；不得替换为新的颜色，
否则会把未注册的视觉 OOD 混入 Adapter 检验。GoalSpec 与动力学规则分离，本轮不进入
Adapter。

Rule code 固定为两个字段各自的 one-hot 拼接，所以长度为 4、恰有两个 1。它不是 learned
Rule Encoder，也不是四类 one-hot。null 只触发 P0 bypass，不是第五条合法规则。

### 3.2 E0 必过项

- 四规则 canonical serialize/parse/round-trip；非法、额外和重复字段拒绝；
- 解释器在注册 contexts 上与 reference environment 一致；
- 单字段 flip 只按语义改变 strict successor；四个 neutral contexts 在四规则下完全相同；
- 同 root 四规则共享 layout、grounding、current state 与 action；
- 模型输入不含 root、split、stratum、gold effect、target latent 或 scorer metadata；
- null gate 精确走同一个 P0 调用路径；
- actual two-event history 的 compatible rule 集合为 singleton，删除关键后果后不强制唯一；
- 输入碰撞审计检查相同公开 `(history_context,current,action,rule)` 是否对应多个真实目标。

E0、身份、配对或 scorer 合同失败使实验无效；模型无法学习不是 E0 失败。

## 4. 数据与独立单位

### 4.1 完整 root panel

独立单位是 base root。每个 root 固定 8 contexts × 4 rules：

| factor | contexts | 状态与动作 |
|---|---|---|
| mapping | `mapping_slot0/1` | 两门 closed，站在相应 switch 执行 `INTERACT` |
| response | `response_slot0/1` | 两门 open，站在相应 switch 再次 `INTERACT` |
| neutral | `neutral_free_move` | 一个合法 MOVE |
| neutral | `neutral_blocked_move` | 一个撞墙/边界 MOVE no-op |
| neutral | `neutral_off_switch_interact0/1` | 两个注册非 switch 站位执行 `INTERACT` |

每个 root 恰有 32 行。strict pair 的两个方向、四规则、context、lineage、Adapter seed、
decoder 和动作都只是 root 内重复。root estimand 先让 mapping/response/neutral 三个 factor
等权，再在 factor 内让 context、pair 和方向等权。

### 4.2 splits 与 strata

正式 split 是 train 4096、validation 512、confirmation 1280 roots。三者按 root 与语义
D4 orbit 隔离，并在 32 个公开 `topology_family × D4_orientation × palette_slot_permutation`
strata 内等额。bootstrap 使用固定 `1/32` stratum 权重。

生成器只能依据公开符号约束、orbit freshness 和注册 schedule 接受/拒绝 root，不能读取
任一模型分数或 latent。每行保存 `root_id/orbit_id/stratum_id`。前序 freshness 由 runtime
显式提供 manifests 或可审计的 fresh namespace 声明；包不猜服务器路径。

`smoke-symbolic` 只能取自事前冻结的 development reserved bank：独立 namespace/seed，
每个 split 预留 32 个 roots。所有正式 split 生成入口必须无条件排除完整 reserved orbit
集合；runtime prior 即使让正式接受序列后移，也不能重新引入 smoke。smoke 不改变正式
split 的 seed、schedule 或固定分母，也不能作为正式结果数据。

### 4.3 confirmation 生命周期

`prepare_symbolic_data` 必须显式接收 splits：

- train 可先生成；validation 可与 train 同阶段生成或在冻结 train manifest 后生成；
- confirmation 不得作为默认副作用；
- confirmation 只能在 checkpoint collection 与 neutral tau 冻结、一次 validation 完成且
  validation 所用分析代码冻结后，由单独 unlock receipt 解封；receipt 绑定 checkpoint
  registry、validation report、analysis freeze 与 neutral tau receipt 的 SHA-256，并在生成
  confirmation 前重新验证这些实际工件；
- confirmation 一旦暴露不得覆盖或重抽。

validation 只做一次协议演练，不选择 seed、checkpoint、学习率、loss、tau、架构或阈值。
若发现实现错误，登记新协议并换 fresh validation/confirmation。

## 5. 冻结来源与唯一训练变量

### 5.1 来源

绑定既有 encoder identity 与三个 J2f lineages，不按 R1 表现选择。视觉条件是来源语义的
一部分：`r896__salient__operational`、salient renderer、896 RGB、注册的 red/blue
switch/door palette、`[49,768]` latent、float16 cache 精确 round-trip；history context、
loss 与 scoring 为 float32。

三个 Predictor 与三个 decoder 按注册顺序一一配对：`3101→2901`、`3102→2902`、
`3103→2903`。它们是三个技术重复，不形成 3×3，不择优，不加权选模。训练前后均核验
JEPA、P0 和 decoder 状态不变；planner 不进入本 revision 的可执行资格链。

### 5.2 Adapter

正式 P0 context 是：

```text
h_null = P0.encode_history(two placeholders, valid=[false,false])
delta_h = Linear(4,32) -> GELU -> Linear(32,128)
h_rule = h_null + delta_h
prediction = P0.predict_next(h_rule, current, action)
```

参数数为 `(4×32+32)+(32×128+128)=4384`。最后线性层零初始化，dropout 为 0。
MOVE 精确 bypass Adapter。null 直接调用同一 P0 path，不能通过零 code 猜测实现 bypass。

正式 arm、blind arm、shuffled arm 各自训练独立 Adapter；只有 Adapter 参数可更新。

## 6. 损失与固定训练预算

先按 J2f residual scale 把真实 successor 转为 normalized target delta。对每行：

```text
rel_mse(x,y) = mean((x-y)^2) / mean(y^2),  若 mean(y^2) > 1e-8
             = mean((x-y)^2),              否则

L_absolute       = rel_mse(pred_delta, true_delta)
L_counterfactual = rel_mse(pred_delta_r - pred_delta_flip,
                           true_delta_r - true_delta_flip)
L_neutral_pair   = raw MSE(pred_delta_r, pred_delta_flip) on neutral pairs
L_neutral_base   = raw MSE(pred_delta_rule, detached_null_delta)
                   on explicit neutral contexts

L_total = L_absolute + L_counterfactual
        + 0.25 × (0.5 × L_neutral_pair + 0.5 × L_neutral_base)
```

每一项先在完整 root 内按注册 estimand 聚合，再对 roots 平均。不能让行数多的 factor 获得
更大权重。

每个 lineage×seed×arm 固定 AdamW：learning rate `1e-3`、weight decay `0`、gradient clip
`1.0`、无 scheduler、无 early stopping。每 update 是 32 个不同完整 roots；4096 roots
每 pass 无放回一次，共 16 passes=2048 updates。micro-batch 可适配，但必须保留同一个
optimizer step 的 32-root estimand。成功实例只保存固定最后更新 checkpoint；注册数值失败
实例改为保存最后有限状态和失败
receipt，不得把该部分状态用于正式推理。

## 7. 训练 arms 与唯一 shuffled artifact

| arm | 训练输入 | 排除的解释 |
|---|---|---|
| `correct` | oracle factorized rule code | 正式语义处理 |
| `rule_blind_capacity` | 所有行固定 `[.5,-.5,.5,-.5]` | 只是多了参数/容量 |
| `shuffled_rule_train` | frozen root shift 后的合法 rule code | root/layout/顺序捷径 |

blind 向量不触发 null。shuffled schedule 只由 `schedules.py` 唯一 builder 在 data 阶段生成
一次并保存；训练必须 load+validate，禁止重建。每个 stratum×context 的 gold×input `4×4`
表 16 格完全等计数，条件 MI 精确为 0。validation/confirmation 输入回到 canonical
correct/flip codes，不能延续训练时的假字典。

三 lineages×五 Adapter seeds×三 arms 共 45 个实例；arm 间使用配对初始化、root order 和
更新预算。成功实例必须完成 2048 updates；若出现注册的 Adapter/Predictor 输出、loss、
gradient、gradient norm 或 optimizer 后参数非有限，则保存最后有限 Adapter 状态和失败
位置，正式评估整项生成 `model_failure=0`。这类失败是终态结果，不能删除、替换或重跑；
数据、shape、pair、来源或环境合同错误仍使运行中止，不能伪装成模型失败。

## 8. 评估 panel

所有正式 roots、lineages 和 seeds 跑：

- `correct_rule`，以及在同一 current/action query 上显式改码后重新 forward 的
  `mapping_flip`、`response_flip`；
- `both_flip` 同样显式 forward，作为描述性诊断；
- `null_rule`；
- 两个独立 checkpoint 负控；
- `actual_history_context` 描述性来源参考；
- `real_next_ceiling` decoder 正控。

`actual_history_context` 使用同 root/rule 的两个真实 INTERACT 事件，经冻结 P0
`encode_history` 得到；它不训练 Adapter，也不参与选模。

### 8.1 双向 latent 主指标

对 factor `f` 的一对合法规则 `r,r^f`，两个真实后继为 `y_r,y_f`，同一 checkpoint 的
预测为 `h_r,h_f`：

```text
S_f = 0.5 × [ I(d(h_r,y_r)+eps < d(h_r,y_f))
            + I(d(h_f,y_f)+eps < d(h_f,y_r)) ]

J_f = I(两个方向同时成立)
eps = 1e-12
```

`d` 是冻结 encoder latent 上逐元素 float32 MSE。tie、NaN、timeout、非法 shape 和模型
缺失行在相应固定分母中计 0。

blind/shuffled 计算相同 S/J，并报告 `ΔS=correct-control`。mapping/response 分开判定。

### 8.2 effect 与 neutral

strict effect 必须两个方向的 decoder 输出都等于各自反事实真值，不能只看“发生变化”。
decoder tie、拒绝或非法类别计 0。

neutral tau 只用 train target 冻结：对每条 mapping/response strict row 计算

```text
E_row = mean(target_normalized_delta²)
```

每 root 内分别平均 mapping 与 response rows，再让两 factor 各占 `0.5`，得到
`E_root`；`tau = 0.05 × median_train_roots(E_root)`。在 validation 前把全部 root values
保存为不可覆盖的 JSONL，并在 `artifacts/thresholds/neutral_tau.json` 绑定其文件/内容
SHA-256、median、tau、config hash 与输入 feature identities。
每次 validation/confirmation 加载 tau 时，都必须从 checkpoint registry 绑定的当前 train
FeatureStore 逐 root 重算上述能量并与 receipt 完全比对；不能只验证一份自洽但可任意改大的
JSONL。

正式 neutral 判据：

```text
pair: raw MSE(pred_delta_r,pred_delta_flip) <= tau
base: raw MSE(pred_delta_rule,target_delta)
      <= raw MSE(null_delta,target_delta) + tau
effect: 对每个 root×context×lineage×seed，四规则 decoded effect 必须联合地
        全部等于真实 neutral effect，才记 1；任一规则失败则该 context 记 0
```

tau 不进入训练 loss，也不能在 validation/confirmation 重估。

### 8.3 functional projection 的安全边界

本 revision 不注册 functional qualification，也不接受通用 `planner_factory`。原因是通用
工厂若收到完整 context rows，就能看见 target、true effect、rule ID 或 gold action，再自行
构造分数；这种输出不能证明冻结 planner 真正使用了候选后继。因此报告固定输出
`indeterminate_no_registered_narrow_planner`，并且无论 latent/effect 多高都不允许直接接
Reader。

下一协议若要资格化功能链，必须先注册窄 request/output schema：包内持有 gold 与 scorer
metadata，只把五动作候选及必要的公开 planner 输入交给冻结 planner，并绑定同一 planner
身份后由包内重算选择与正确性。本轮不把这项未实现的未来门伪装成已运行实验。

## 9. 统计

先把所有技术重复与 root 内 rows 聚合成每 root 一行。95% CI 使用固定 seed 的 10000 次
stratified paired percentile root bootstrap，quantiles `[.025,.975]`，32 strata 各权重
`1/32`。所有比较在同一 bootstrap draw 中保留条件配对。

逐 lineage、逐 Adapter seed、逐 compatible decoder pair 点估计必须另报；再做
leave-one-lineage-out 和 leave-one-seed-out。它们只诊断单一技术重复驱动，不改变 n。

## 10. 有效性、资格门与状态机

### 10.1 两层正式有效性与一个固定不可判定边界

1. `core_validity`：E0、来源身份、冻结、root/orbit/stratum、32-row panel、固定分母、
   scorer、schedule、null exactness 全通过；
2. `effect_readout_validity`：real-next observable-effect accuracy 的 root-bootstrap CI 下界
   `>0.90`；失败使 effect/readout indeterminate，但 latent 仍可解释；
3. functional projection：按第 8.3 节固定不可判定，不进入本 revision 的资格门。

来源身份缺失/错误是 `invalid`。来源存在但 decoder 正控没有 headroom，是 effect
`indeterminate`。两者不能混写。

### 10.2 dynamics qualification

按优先级唯一判定：

1. `invalid`；
2. 任一注册实例出现算法数值失败：`algorithmic_training_failure`；
3. blind 或 shuffled 的 mapping/response S CI 没有完整落入 `[0.45,0.55]`：
   `negative_control_non_equivalence`；该状态只说明负控不等价，不预先认定是控制臂容量或
   优化、schedule 或配对、输入捷径还是数据泄漏；
4. 任一 factor 的 S 或 J CI 下界不大于 `0.50`：`no_reliable_rule_signal`；
5. 有可靠信号但实用门未齐：`rule_signal_present_but_not_qualified`；
6. 全部门通过：`dynamics_adapter_qualified`。

latent dynamics 实用门同时要求：

- core validity；
- mapping/response 的 correct S、J CI 下界均 `>0.80`；
- 两个 factor 的 correct−blind、correct−shuffled ΔS CI 下界均 `>0`；
- blind/shuffled 的 S CI 完整在 `[0.45,0.55]`；
- neutral pair、base CI 下界均 `>0.90`；
- 三个 lineages 的两个 factor 主差方向都正；至少四个/五个 Adapter seeds 的两个 factor
  都正，且不存在单一 lineage/seed 独自贡献全部效果。

effect/readout 单独要求 real-next effect CI 下界 `>0.90`，再要求 correct strict effect_joint
下界 `>0.80` 与 neutral 四规则联合 effect 下界 `>0.90`。effect 状态不反写 latent
dynamics 状态。functional 在本 revision 固定不可判定，因此本包永远不直接允许接入
Reader。

## 11. 完整结果到下一步的映射

| 结果 | 下一步 |
|---|---|
| 合同/来源/配对/scorer/null 失败 | 修实现并注册 fresh validation/confirmation |
| 任一注册训练实例发生数值失败 | 保留其固定零分，检查 failure receipt；新训练必须注册新协议 |
| blind/shuffled 不等价随机 | 定位 schedule、可见 identity 或配对捷径，不解释 correct |
| 16/32 train roots 也不能记忆 | 优先检查注入、梯度和优化；注册单一 recipe 修订 |
| 小样本可记忆但 fresh roots 失败 | 改归纳偏置或数据覆盖，不接 Reader |
| 同公开输入对应多个目标 | 加最小公开 history state 后重做 R1 |
| latent 过、real-next decoder 不过 | 保留 latent 结论，先资格化 readout |
| strict 过、neutral 不过 | 加强 gating/neutral recipe，注册新版本 |
| dynamics 合格、effect indeterminate/fail | 保留 latent 结论，先资格化或修复 readout，不接 Reader |
| dynamics+effect 合格 | 冻结 R1 Adapter recipe；另注册窄 planner 协议，不重训 Adapter、不接 Reader |

本轮不因性能低提前停止注册条件。低分、NaN、timeout 和失败 seed 是结果，不是重跑理由。

## 12. 必须保存的工件

- E0 round-trip、解释器、strict/neutral 与输入碰撞 audit；
- root/context/frame manifests、split/orbit/stratum audit；
- runtime renderer factory、encoder、三组 predictor/decoder pair 的身份 receipts；
- float16 latent round-trip 与 float32 history-context receipts；
- 唯一 shuffled schedule artifact、schedule SHA 与文件 SHA；
- 45 个注册训练终态：成功项 fixed-final checkpoint，数值失败项为最后有限状态、失败位置和
  固定零分 receipt；并保存训练曲线、gradient/parameter-change 和 root schedules；
- train-only neutral tau receipt；
- validation report、checkpoint registry、analysis freeze 与 confirmation unlock receipt；
- confirmation 的完整逐 root/condition/model-failure rows；
- bootstrap、逐 lineage/seed、LOLO/LOSO 与最终机器状态；
- 实际环境、工程适配和所有协议偏差。

最强允许声明仅是：在注册四规则 DSL、新 root、冻结 JEPA/Predictor 来源和匹配反事实
面板中，小型 oracle Rule Adapter 是否提供了正确、可干预、跨布局稳定且可被冻结下游
利用的 Predictor context 接口。本实验不比较没有 JEPA 的等价系统，因此无论结果如何都
不能声称 JEPA 是必要的。
