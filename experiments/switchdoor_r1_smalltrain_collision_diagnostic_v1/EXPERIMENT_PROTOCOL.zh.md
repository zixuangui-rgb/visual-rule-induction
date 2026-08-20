# SwitchDoor R1D：小训练集记忆与公开输入碰撞诊断协议

> 状态：预注册参考实现，尚未产生本诊断的服务器结果。
> 协议 ID：`switchdoor-r1-smalltrain-collision-diagnostic-v1`。
> 唯一机器事实源：`config/experiment.json`。本文负责解释，不另立一套数字或判据。

## 1. 为什么做这一步

父实验 R1 已完成有效运行，并落入 `no_reliable_rule_signal`：正确 rule code 没有在
mapping 与 response 两个因素上都形成可靠的新-root信号。这个结果说明原 Adapter 没有
通过资格门，但没有告诉我们失败发生在哪一层。

现在至少有三种解释仍然同时成立：

1. 模型真正看到的公开输入并不足以唯一决定 target；
2. 公开输入足够，但固定的 Adapter、注入位置、损失或优化路径连很小的训练集也学不住；
3. 小训练集可以学住，问题主要出在扩大数据后或从 train 到 fresh root 的泛化。

本诊断只负责把这三类情况分开。它不改 Adapter，也不再次查看 validation 或
confirmation 数据。

## 2. 唯一研究问题

在保持父 R1 的冻结 Predictor、公开输入、4384 参数 Adapter、损失和优化器完全不变时：

```text
父 R1 train FeatureStore
  ├─ 全 4096 roots：同一实际有效输入是否对应多个 target？
  └─ 事前固定的 nested 16/32 roots：原 recipe 能否在极端重复曝光下逐项记住？
```

这是 failure-localization，不是一个新的 R1 资格实验。即使 32 roots 全部记住，也只表示
固定 recipe 在小型训练面板上具有可训练性，不表示它能泛化到 fresh root。

## 3. 父实验绑定与信息隔离

诊断必须绑定机器配置中注册的父 commit、父 scientific-config SHA、三组 Predictor 来源、
train FeatureStore receipt、train-only neutral tau 和正式 R1 result report。result report 只
用于核验触发状态确实是 `no_reliable_rule_signal`。

本诊断只允许读取父实验的 train 数据。以下行为会改变研究问题，必须 fail closed：

- 用 validation 或 confirmation tensor、逐 row 结果或分数挑 root、设阈值或训练；
- 从父 R1 已训练 Adapter checkpoint warm-start；
- 根据本诊断中间结果换 root、换 seed、延长预算或重启失败 job；
- 在输入中加入 actual history、root/context identity 或其他原 R1 不可见字段。

服务器路径、CUDA、进程数和 checkpoint loader 属于环境层，可以适配并记录。

## 4. 两个固定且嵌套的训练面板

### 4.1 32-root 面板

父 train split 有 32 个公开 strata。每个 stratum 内只使用 root/orbit identity、固定
selection seed 和协议 ID 计算 SHA-256 排名，选择 digest 最小的一个 root。selector 不得
读取 latent、target、effect、父 R1 分数或本诊断分数。

所以 32-root 面板恰好每个 stratum 一个 root，覆盖全部
`topology × D4 × palette-slot` 组合。

### 4.2 16-root 面板

16-root 面板必须是上述 32 roots 的真子集。它覆盖全部
`2 topology × 8 D4` cells；每个 cell 根据事前注册的 checkerboard 公式留下一个 palette，
最终 identity/swap 各 8 个。这样两个 tier 的差异只在于是否同时包含每个 cell 的第二个
palette 条件，而不是换成两批无关 roots。

selector 输出必须冻结为 selection manifest。调换父 manifest 行顺序、修改 target 或修改
feature 内容，都不能改变 root 选择。

## 5. 训练设计

job grid 是：

```text
2 tiers × 3 Predictor lineages × 5 原 R1 Adapter seeds × correct arm = 30 jobs
```

不训练 blind 或 shuffled arm。它们已经在父 R1 中回答负控问题，不能帮助判断正确 rule
路径是否有能力记住一个固定小面板。

每个 `tier × lineage × seed` 都从新的、父 R1 兼容的 zero-output-projection Adapter 开始。
同一 lineage×seed 在 16/32 tier 的初始 Adapter state 必须一致，但两个 job 相互独立：
32-root job 不能接着 16-root checkpoint 训练，也不能使用父 R1 终态。

优化器、学习率、weight decay、gradient clip、loss 组成、root-first reduction 和 dtype 语义
完全沿用父 R1。每个 job 固定运行 2048 optimizer updates；每一步都看见该 tier 的完整
16 或 32 roots，并让 roots 等权。因此每个 root 都被看见 2048 次，而父 R1 中每个 root
只被看见 16 次。这已经是很强的 memorization pressure，不再追加 8192 steps 或事后扩展。

两个 tier、30 个 jobs 都无条件跑完。固定 milestones 只保存学习轨迹，主判定只看
update 2048 的 fixed-final checkpoint。曾在中间通过但终点失败只能记为
`transient_fit`，不能选择中间 checkpoint 冒充通过。

注册的数值失败保留最后有限状态与 failure receipt，在固定分母中 `run_pass=false`；不能
换 seed 或重跑。其他 jobs 仍继续完成。

30 个终态必须进入同一个冻结 registry。registry 绑定 nested panels、父 train FeatureStore、
各 Predictor identity，以及所有 jobs 实际共用的一份诊断/父训练语义源码 receipt；训练后
再改输入、loss、scorer 或来源代码不能继续沿用同一 registry。

## 6. 什么叫“小训练集记住了”

本诊断不使用一个任意的 total-loss cutoff，因为 total loss 可能让 mapping、response 或
neutral 中的一项被其他项平均掩盖。它也不使用平均 S/J 达线。

对 final checkpoint，沿用父 R1 的 latent 距离和 tie epsilon。对于每个
`root × factor × context × undirected rule pair`，同一个 checkpoint 分别输入 pair 两端的
合法 rule code：

```text
direction r:
  predicted(r) 必须严格更接近 target(r)，而不是 target(r_flip)

direction r_flip:
  predicted(r_flip) 必须严格更接近 target(r_flip)，而不是 target(r)

J_pair = 两个方向同时正确
```

`mapping_factor_fit` 要求所有 mapping pair 的 `J_pair=1`；
`response_factor_fit` 要求所有 response pair 的 `J_pair=1`。任一 root、context、pair 或方向
失败都不能被平均掉。

neutral 继续使用父 train split 在 R1 validation 前冻结的 tau：每个 neutral pair 都必须
通过 rule-flip invariance，每个 neutral row 都必须不比 null 基线差出 tau 以上。

一个 job 的 final `run_pass` 当且仅当：

```text
2048 updates 完整且数值有限
AND mapping 每个 strict pair 双方向全对
AND response 每个 strict pair 双方向全对
AND 每个 neutral pair 全过
AND 每个 neutral base row 全过
```

父 decoder 的 observable-effect 结果、完整 loss 曲线、gradient norm 和参数变化全部报告，
但 decoder 不进入 latent memorization 门。否则会把父 R1 已观察到的 readout 限制误判成
Adapter 不能学习。

## 7. exact public-input collision

exact audit 扫描父 train FeatureStore 的全部 4096 roots，而不是只扫选中的 32 个。每个
tensor 都先按父 receipt 校验，再用 `dtype + shape + C-order tensor bytes` 建 canonical
identity。

有效输入 key 必须忠实对应真实 forward：

```text
Predictor lineage/state identity
+ formal h_null tensor
+ current latent tensor
+ action
+ valid_rule（正式 train 行固定为 true）
+ INTERACT 时的 canonical rule-code bytes
   或 MOVE 时统一的 BYPASS
```

MOVE 会精确绕过 Adapter，所以不能把 MOVE 行的不同 rule ID 写进 key 来人为制造“输入
不同”。同样，root、row、context、stratum、target 和 gold effect 都不得进入 key。

- 同一个 effective key 对应多个 lineage-specific float32 target-normalized-delta tensor
  identities：`contradictory collision`；同时保留经验证的 target-latent identity；
- 同一个 effective key 在多行或多 roots 出现，但 target 相同：`concordant duplicate`。

后者不是冲突，只说明有效独立输入数小于注册行数，必须单独报告 multiplicity。前者说明
在已观察 train panel 和注册精度下，当前输入到精确 target 不是函数。报告还应给出 target
delta 距离及真实 observable effect 是否冲突，但二者必须分栏，不能混成一个含糊布尔值。

exact collision 有结构性解释优先级，但不能触发提前停止：30 个训练 jobs 仍全部完成。

## 8. near-collision sensitivity

near audit 是可选的固定描述，不进入状态机。若执行，只在冻结的 32-root panel 内对不同
root 做 exhaustive 配对，并要求 lineage、action、effective rule path 相同。

输入距离是两个 restored float16 current latent 的 raw float32 MSE。epsilon 只由父 train
feature receipt 在诊断前已冻结的最大 float32→float16 quantization MSE 决定：

```text
epsilon = 4 × max_quantization_error
near iff input_distance <= epsilon
```

系数 4 来自平方三角不等式的上界，而不是看 target 后调出来的。epsilon 不允许 runtime
override，并与父 receipt SHA 一起写入报告。若该 scale 缺失或非有限，near 状态写成
`descriptive_near_collision_unavailable`；exact audit 与 overfit 仍可完成。

near pair 的 normalized target-delta MSE 是否严格大于父 tau，以及真实 observable effect
是否不同，分别报告。near 的存在和缺失都不能证明公开输入充分或欠定，也不能单独决定
是否加入 history。

## 9. 聚合，不做伪统计推断

本诊断对事前固定训练面板作精确陈述，不估计一个 fresh-root population effect，因此不做
bootstrap 或置信区间。独立结构单位仍是 complete base root；lineage 和 Adapter seed 是
技术重复，不是额外样本量。

某 tier 的 `robust_fit` 要求三个 Predictor lineages 每个都至少有 4/5 seeds final
`run_pass=true`。mapping 与 response 还要按同一规则分别给出 factor profile。报告不能只
展示最好的 seed、最好的 lineage 或一个总平均。

## 10. 结果状态机

状态优先级由机器配置唯一规定。所有训练和审计先完整完成，再按优先级归类：

1. `invalid`：父身份、train-only firewall、来源冻结、selector、30-job 分母、scorer 或
   工件无法复核；
2. `exact_public_input_target_collision`：存在 exact contradictory key；
3. `diagnostic_algorithmic_training_failure`：无 exact 冲突，但至少一个注册 job 数值失败；
4. `robust_32_root_memorization`：16 和 32 两层都 robust；
5. `capacity_or_optimization_scaling_limit`：16 robust，32 不 robust；
6. `nonmonotonic_training_instability`：32 robust，16 反而不 robust；
7. `partial_seed_lineage_or_factor_fit`：没有 robust tier，但至少一个 job 或 factor 出现部分 fit；
8. `no_16_root_task_fit`：连 16-root 层都没有任何注册的 final job/factor fit。

near sensitivity 只作为正交描述附在最终报告中，不覆盖上述状态。

## 11. 结果能说明什么

- exact contradictory collision：当前注册 tensor 在观察到的 train 数据上不足以唯一指定
  精确 target。下一协议要保留一个公开 differentiator；history 是候选，但本诊断没有证明
  它是唯一方案。
- 无 exact collision 且 16 roots 也学不住：嫌疑集中到 Adapter 注入、表达能力、loss、
  optimizer 或实现路径；本实验不能继续区分是哪一个。
- 16 能学住、32 不稳定：首先是容量或优化随小幅复杂度增长退化，不能直接说公开状态不足。
- 32 roots 稳定学住：原 recipe 在强重复下有 tiny-panel trainability；父 R1 的 full-train→
  fresh 失败更像泛化、数据覆盖或归纳偏置问题，但三者仍需新实验区分。
- 部分 seed、lineage 或 factor 通过：说明过程不稳定或具有 factor 选择性；不能挑最好的
  technical repeat 当证据。

“没有发现 exact collision”只是在有限 train panel 中未观察到矛盾，不等于证明 public
state 充分。“小训练集能记住”也不等于模型学会了可泛化规则。

## 12. 完成定义

完成必须同时具有：父绑定 receipt、嵌套 panel manifest、完整 exact collision raw groups、
30 个固定终态或注册数值失败 receipt、完整 loss/gradient 曲线、逐 pair/逐 root final rows、
机器最终状态和环境适配记录。near audit 可以是完整描述报告，也可以是明确的 unavailable
状态。

本包不产生 Reader、planner 或通用世界模型证据。任何修改 Adapter、加入 history、改变
优化预算或测试 fresh roots 的工作，都必须成为后续单独注册的实验，而不是本诊断的临场
修补。
