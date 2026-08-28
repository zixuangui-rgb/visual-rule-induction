# 实验协议：Switch-Door V-JEPA 平衡 Probe 桥接 v2

## 1. 唯一研究问题

J0.5 v1 已经证明：符号规则辨识和规划链可以工作，但旧线性 probe 在新布局中
大量把红蓝开关误认成 agent。事后审计发现，旧 probe 的 3072 张去重训练图里，
agent 位置 3072/3072 都在红开关或蓝开关上。

本实验只回答：

> 在保持 V-JEPA checkpoint、输入、特征层、7×7 池化、线性头容量、损失、
> 优化器、训练步数、随机种子和闭环算法不变时，只修复 probe 训练图中的
> agent 位置覆盖，能否恢复新布局上的整状态读取和 J0.5 闭环能力？

J0.5 v1 目录和结果保持不变。v2 使用新的数据 ID、probe 权重、开发集和确认集，
不得覆盖或把 v1 的已解盲 confirmation 当作新确认结果。

## 2. 本轮改变什么，不改变什么

### 2.1 唯一有意改变的训练因素

旧 probe 每个 root 的六张训练图都把 agent 放在开关上。v2 仍然使用上游
`train` 的 512 个 root 和 `dev` 的 128 个 root，也仍然各取六张图，但改成：

- 四张图：agent 位于四个不同的普通可通行格，分别对应门状态
  `00/01/10/11`；
- 一张图：agent 位于红开关；
- 一张图：agent 位于蓝开关；
- 两张开关图的门状态按 root 序号循环，使每个“开关颜色 × 门状态”组合在
  全 split 精确平衡。

因此训练和 selection 仍分别是 3072、768 张图。不能靠增加数据量解释变化。

### 2.2 固定不变

- `facebookresearch/vjepa2_1_vit_base_384`；
- 同一源码 commit 和同一 checkpoint SHA-256；
- `r896__salient__operational` renderer；
- 384 输入、原生 24×24 patch token、CPU 7×7 adaptive average pooling；
- float16 特征缓存；
- 768→7 shared spatial linear head；
- agent、开关位置的逐格交叉熵，门的“位置×状态”联合交叉熵；
- AdamW、学习率 0.03、weight decay 0.0001、200 步；
- 每 10 步在 selection 上检查一次；
- 按 root 等权训练；
- selection 指标为 root-macro `state_exact`，并列取最早 step；
- 三个原随机种子独立训练和报告；
- v1 的四条件闭环、64 动作预算、精确候选删除、BFS 和真实环境评分。

除上述分布修复外，不解冻 encoder，不加 MLP，不加数据增强、时间平滑、合法
位置投影、top-k 回填、seed 投票或概率 belief。

## 3. 三类数据及信息隔离

### 3.1 `probe_train`

- 512 个上游 train root；
- 每 root 六张平衡状态图，共 3072 张；
- 只用于拟合 probe。

### 3.2 `probe_selection`

- 128 个上游 dev root；
- 每 root 六张平衡状态图，共 768 张；
- 只用于每个 seed 选择固定训练 step；
- 不作为最终证据。

train 与 selection 的 root 和 D4×全局红蓝交换 orbit 必须零重叠。

### 3.3 冻结后的 `probe_confirmation`

- 科学源码、配置和新 probe 权重身份冻结后，生成 128 个全新 root；
- 每 root 八张图：普通格×四门状态、红/蓝开关各一张、红/蓝门格且对应门
  打开各一张；
- 共 1024 张；
- 与上游所有 scorer-only root、v1 dev/confirmation、v2 dev 及 train/selection
  的 orbit 零重叠；
- 新旧 probe 在完全相同的图片上配对评估。

confirmation 一旦查看，不得再用于选择 step、修改数据、换 seed 或只重跑错题。

## 4. 模型无关的图片可读性控制

每张生成图片必须通过 renderer 自带的像素审计：

- 只能在真值 agent 格检测到 agent 颜色；
- 红蓝门开关状态可以从门区域恢复；
- agent 压在开关上时，开关颜色环仍然可见；
- PNG 必须与相同符号状态的确定性重渲染一致。

这是“题目在像素上可解”的输入有效性检查，不是学习模型成绩，也不得进入
probe 性能平均。

## 5. 静态 Probe 评估

`probe_confirmation` 同时运行：

- v2 balanced heads；
- v1 legacy heads。

两套 head 使用同一冻结特征、同一图片、同一 seed 编号。主要报告：

- root-macro 七字段 `state_exact`；
- root-macro `agent_position_exact`；
- 各字段 exact；
- new − legacy 的 root 配对差值和 10,000 次 root bootstrap 95% 区间；
- 按普通格、开关格、门格的 agent 切片。

三个 seed 分别保留，不能选最好 seed或投票。旧 head 对照只用于说明训练分布
修复的效果，不接入 v2 正式闭环。

## 6. 闭环复验

新 heads 先在 32 个全新 dev root 上运行原 J0.5 四条件：

| 条件 | 动态状态 | 规则 |
|---|---|---|
| `symbolic_full_rule` | 精确环境状态 | 精确规则 |
| `symbolic_state_only` | 精确环境状态 | C0–C3 候选推断 |
| `visual_full_rule` | 冻结 V-JEPA + v2 probe | 精确规则 |
| `visual_state_only` | 冻结 V-JEPA + v2 probe | C0–C3 候选推断 |

dev 只允许修复会破坏科学合同的实现问题。低分、agent 读错、候选集为空或动作
耗尽都是有效结果，不是停跑条件。

dev 完成并通过有效性审计后冻结。随后生成另一批 128 个全新 confirmation
root，并完整运行四条件。每个 root 都运行 C0–C3；视觉条件的三个 seed 分开。
正式固定分母为：

```text
128 roots × 4 rules × (2 symbolic + 2 visual × 3 seeds) = 4096 rows
```

主指标仍是一个 root 的四条规则是否全部满足条件成功定义：

- full-rule：真实环境到达目标；
- state-only：真实环境到达目标且唯一推断正确规则。

置信区间以 root 为独立单位做 10,000 次 cluster bootstrap。

## 7. 划分和泄漏控制

新 dev、probe confirmation 和闭环 confirmation 均排除：

- 上游每个 scorer-only split；
- J0.5 v1 dev 与 confirmation；
- 已生成的 v2 split；
- D4 几何对称和全局红蓝交换下的等价布局。

生成器必须确认每个闭环 root 在 C0–C3 下都合法、可解、可辨识，两个符号条件
都能在 64 步内完成。

## 8. 硬检查与非门控结果

只有以下情况停止并修复：

- 数据标签冲突、图片不可读或 split/orbit 泄漏；
- encoder、checkpoint、旧/新 probe 身份错误；
- selection 或 confirmation 信息角色被破坏；
- 动态真值泄漏到视觉条件；
- frame/action/step 错位；
- 缺失、非有限输出或分母不完整；
- 成功未由真实环境评分；
- 运行故障。

本实验没有准确率或成功率硬门。无论 probe 或 dev 分数高低，都完成预定的静态
和闭环 confirmation。训练 step 的 selection 是预先定义的模型选择过程，不是
决定是否继续实验的性能门。

## 9. 结论边界

如果 balanced probe 显著优于 legacy 且闭环恢复，可以说：

> 冻结 V-JEPA 表征足以让同容量线性头读取本任务状态；v1 的主要失败来自
> probe 训练分布捷径。

如果静态读取恢复但闭环仍失败，问题位于单帧指标到逐步闭环之间，例如偶发
错误放大或确定性 belief 过脆。

如果 balanced probe 在普通格仍失败，才能进一步比较 DINO、不同 V-JEPA
层/池化或轻量非线性 readout；仍不能仅凭一个 head 宣称 V-JEPA 本体缺失信息。

本轮不训练 action-conditioned JEPA，不测试 latent dynamics、LLM、LoRA、
代码生成或 ARC-AGI-3。

