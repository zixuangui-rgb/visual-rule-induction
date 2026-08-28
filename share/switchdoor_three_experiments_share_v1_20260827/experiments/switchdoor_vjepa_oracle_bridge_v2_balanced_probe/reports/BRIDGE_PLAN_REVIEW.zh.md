# J0.5 v2 桥接重跑计划审查

> **文档状态：历史审查草案。** 后续正式执行以
> `EXPERIMENT_PROTOCOL.zh.md` 和 `config/experiment.json` 为唯一事实源。
> 审批后的关键修订是：probe train/selection 有意复用上游 train/dev 的
> 512/128 个静态 root，只重新生成平衡状态图，以便把“状态采样分布”保持为
> 唯一变化。所以下文关于“train/selection 使用全新 roots、排除全部 1060 个
> v1 orbit”的早期建议已被正式协议取代；它只保留为设计过程记录，不是运行
> 要求。最终执行与结果见 `reports/FINAL_RESULTS.zh.md`。

## 1. 审查结论

J0.5 v1 的实现和正式结果足以支持启动 v2，但 v2 不能简单地把旧 probe
多训练几步后继续使用原 confirmation。最小且因果关系最清楚的修复是：

> 保持 V-JEPA、渲染器、特征池化、线性 probe 容量、训练步数、三个随机
> seed、四个闭环条件和评分方法不变；只把 probe 数据从“agent 永远在开关上”
> 改成覆盖普通格、红开关和蓝开关的新数据，然后在全新的 confirmation
> roots 上重跑同一个 J0.5。

同时加入一个不参与主比较的确定性像素/object oracle。它只从 PNG 和所有条件
本来就知道的静态 `WorldSpec` 中恢复 agent 与门状态，用来证明“画面本身可读，
并且图片到符号桥接没有实现错误”。

这轮没有性能晋级阈值。低准确率、规则推断失败或闭环失败仍然是有效结果；
只有数据泄漏、输入不可解、模型身份错误、分母不完整、step 对齐错误等会使
实验无效。

## 2. v1 只读复核得到的事实

### 2.1 v1 有效的部分

v1 confirmation 包含 128 个新 root、每 root 四条规则、四个主条件和三个
独立视觉 seed，共 4096 条固定分母结果。正式审计通过：

- 两个符号条件均为 128/128 root 四规则全成功；
- 成功由真实环境而非视觉预测判定；
- 每步只观察一次，frame/action/step 对齐；
- 三 seed 分开报告，没有挑最好 seed 或投票；
- 非法预测、空候选和动作耗尽没有被移出分母；
- confirmation 是在科学代码冻结后生成和执行的；
- 没有性能门控。

因此不需要重写规则环境、belief、BFS 规划器、四条件 runner、主评分器或
root-cluster bootstrap。

### 2.2 旧 probe 数据问题比“agent 起点在开关上”更强

对旧 probe 实际训练 manifest 重新计数：

| split | 去重图片 | agent 在红开关 | agent 在蓝开关 | agent 在其他位置 |
|---|---:|---:|---:|---:|
| train | 3072 | 1536 | 1536 | 0 |
| dev | 768 | 384 | 384 | 0 |
| final_iid | 768 | 384 | 384 | 0 |
| final_layout_ood | 1024 | 384 | 384 | 256 |

所以问题不是只有每段轨迹的第一帧有偏置，而是 **全部 train 和 dev 图片的
agent 都在开关上**。旧 `final_layout_ood` 虽有 256 张离开开关的图片，但其
布局和短轨迹结构仍来自同一上游生成机制，不能代替“agent 与开关独立变化”
的评测。

这与 v1 confirmation 的错误模式一致：三个 probe 在新 root 第一帧几乎只在
“真实 agent、红开关、蓝开关”三者中选择；agent 位于普通格时准确率崩溃，
门状态却保持正确。

### 2.3 v1 已经解盲的数据身份

按 `D4 × 全局红蓝交换` 的布局 orbit 计数：

- 上游所有 scorer-only 数据：899 个 orbit；
- v1 dev：32 个 orbit；
- v1 confirmation：128 个 orbit；
- canonical smoke 四种几何形式：合并为 1 个 orbit；
- 四部分互不重叠，合计 1060 个已暴露 orbit。

这些 orbit 在 v2 中都只能作为已暴露/探索性材料，不能进入 probe train、
probe selection、bridge dev 或新的 bridge confirmation。

## 3. v2 唯一研究问题

建议将 v2 的唯一问题写成：

> 在冻结同一个 V-JEPA 2.1 encoder、相同渲染和相同线性 readout 容量时，
> 修复 probe 训练数据中“agent 只出现在开关上”的结构捷径后，新 probe
> 是否能准确提供闭环所需的动态状态，并恢复隐藏规则辨识与任务完成？

该问题允许更换 probe 数据和由此得到的 probe 权重，不允许同时更换 encoder、
readout 容量、planner、belief 更新、图像风格或输入修复策略。否则即使结果
改善，也无法知道改善来自数据覆盖还是其他改动。

## 4. 必须保持不变和必须改变的项目

### 4.1 保持不变

| 类别 | v2 固定项 |
|---|---|
| 环境 | 7×7 Switch-Door、C0–C3、同一转移规则 |
| 图像 | `r896__salient__operational`、896 分辨率、同一 renderer |
| encoder | 同一冻结 V-JEPA 2.1 ViT-B/16 checkpoint、source commit 和输入预处理 |
| 特征 | 同一 24×24 patch 输出、CPU adaptive pool 到 7×7、float16 缓存语义 |
| probe | 同一 `shared_spatial_linear`、7 输出 channel、同一联合门解码 |
| probe 优化 | AdamW、学习率 0.03、weight decay 1e-4、200 steps、每 10 steps 看 dev |
| probe 选择 | 每个 seed 独立按 dev group-macro `state_exact` 选择，平分取更早 step |
| 随机重复 | 保留 v1 三个 seed 数值，三个新 head 分开保存和报告 |
| 输入边界 | 所有条件精确知道静态 `WorldSpec`；视觉端只替换 agent 和红蓝门动态状态 |
| 四条件 | `symbolic_full_rule`、`symbolic_state_only`、`visual_full_rule`、`visual_state_only` |
| 闭环 | 每次执行一步再观察；search horizon 5；最多 64 actions；确定性 BFS |
| belief | 精确一步转移匹配；不加平滑、投影、top-k、真值修复或 seed 投票 |
| 样本量 | bridge dev 32 roots；confirmation 128 roots；每 root C0–C3 全部运行 |
| 主指标 | root 的 C0–C3 是否全部满足条件成功定义 |
| 统计 | root 为独立单位；10,000 次 root-cluster bootstrap；视觉 seed 分开 |
| 运行政策 | 本地执行；固定分母；无性能门；不按分数重跑错题 |

保留相同的三个 seed 数值不是复用旧权重。v2 必须把新权重放在独立目录，
计算新的 SHA-256，并由 v2 config 和 observer 同时验证；旧 head 的哈希必须
被拒绝。保留 seed 的好处是初始化和训练随机性也保持一致，使主要变化尽量只
来自数据。

### 4.2 必须改变

1. protocol ID、实验目录、root ID 前缀和所有结果路径升级为 v2，v1 保持只读。
2. 生成全新的 probe train/selection roots 和图片。
3. 新 probe 数据显式打破 agent 与开关位置的相关性。
4. 训练三个新 probe head，并登记新文件哈希和训练来源。
5. bridge dev 和 confirmation 使用新的生成 seed 与新的 root ID。
6. confirmation 排除全部 1060 个 v1 已暴露 orbit，以及 v2 probe
   train/selection、任何 probe confirmation 和 v2 bridge dev 的所有 orbit。
7. 加入独立的像素/object oracle 诊断输出，但不改变四条件主结果的分母。

## 5. 最小平衡 probe 数据设计

### 5.1 保持原训练规模

为避免把“覆盖改变”和“样本量增加”混在一起，建议保持 v1 的规模：

- probe train：512 个独立 root，每 root 6 张图，共 3072 张；
- probe selection：128 个独立 root，每 root 6 张图，共 768 张；
- 每张 PNG 按 SHA-256 去重；
- train/selection 以 root orbit 隔离，不以单帧为独立单位；
- 两个 split 均排除前述 1060 个 v1 已暴露 orbit。

这使 v1 与 v2 probe 的唯一核心差异成为状态覆盖，而不是更多图、更多步骤或
更大 readout。

### 5.2 每个 root 的六张图

每个 root 固定生成：

1. agent 在普通格 A，门状态 `00`；
2. agent 在普通格 B，门状态 `01`；
3. agent 在普通格 C，门状态 `10`；
4. agent 在普通格 D，门状态 `11`；
5. agent 在红开关；
6. agent 在蓝开关。

其中：

- A–D 必须是四个不同的合法格；
- “普通格”不得是墙、目标、红蓝开关或红蓝门；
- 六个静态特殊对象仍相互独立，遵守 bridge 的新布局分布；
- 红、蓝开关图的门状态按 root `generation_index mod 4` 做循环安排，使每个
  `开关颜色 × 门状态组合` 在整个 split 中精确平衡；
- 因此 train 的 agent 位置构成为：2048 张普通格、512 张红开关、512 张
  蓝开关；四种门状态各 768 张；
- selection 使用完全相同的构造，但来自独立 roots。

普通格的选择应由固定 seed 决定，并记录全局 5×5 内部格分布。至少确认每个
可用内部格在 train 和 selection 中都有覆盖，避免形成新的固定行、列或与某个静态
物体相邻的捷径。

### 5.3 数据有效性检查

下列属于科学有效性检查，而不是模型性能门：

- train/selection root 和 orbit 零重叠；
- 与 v1 已暴露 orbit 零重叠；
- PNG SHA 在 split 内去重且不跨 split；
- 每个 root 恰好六张，普通/红开关/蓝开关计数符合合同；
- 四种门状态和两种开关 context 的计数符合预定循环；
- 标签只由生成器真值产生，隐藏规则不进入图像或 probe 输入；
- 每张图通过 renderer 的 `audit_rendered_state`，证明 agent、门状态和被
  agent 覆盖的开关仍可由像素恢复；
- 所有 encoder 特征和训练 loss 有限；
- 三个 seed 均完成，不能按 selection 分数删除某个 seed。

agent 或整状态准确率低不是无效，也不能据此中止 bridge confirmation。

### 5.4 独立的 probe confirmation 可以保留

当前 v2 参考实现若保留第三个 `probe_confirmation` split，是合理的，但其
角色必须非常清楚：

- 只能在三个 probe head 已按 selection split 选定并写入 artifact manifest
  后执行；
- 不得用于重新选择 best step、改数据、改 loss 或挑 seed；
- 只确认新 readout 在另一批单帧状态上的泛化，不替代 bridge confirmation；
- 其 roots 必须与 train、selection 和全部 bridge roots 在 orbit 上隔离；
- 一旦生成或查看，也必须加入 bridge confirmation 的 forbidden union；
- 低分仍不是停止完整 J0.5 的性能门。

它可以使用比 train/selection 更强的、事先固定的 context panel，例如额外覆盖
agent 位于已打开门格等稀有合法状态；这些结果应单独报告。

## 6. 新 probe 的训练与冻结

每个 seed 的训练流程保持为：

```text
平衡 train PNG
→ 冻结 V-JEPA
→ 24×24 patch feature
→ 固定池化到 7×7
→ 同容量线性 head
→ 原五项损失之和
→ 在平衡 selection 上每 10 step 检查一次
→ 保存 group-macro state_exact 最好且最早的 checkpoint
```

应分别保存：

- train/selection（以及若采用则 probe confirmation）root manifest；
- 图片/标签 manifest；
- V-JEPA 特征 metadata；
- 每 seed 的训练 trace、best step、selection 逐字段结果和原始预测；
- 三个新 head 及 SHA-256；
- probe 数据审计报告。

不需要加入 DINO、随机 encoder、MLP head、更多训练步数或超参数 sweep。这些
会把一个很清楚的数据捷径修复实验变成多因素比较；如果平衡线性 probe 仍失败，
再另开实验比较表示或 readout 容量。

## 7. root 集与泄漏控制

建议维护一个由原始 manifests 现场计算的 orbit 集，而不是只比较 root ID。

### 7.1 生成顺序

```text
v1 已暴露 1060 orbits
    ↓ 排除
probe_train 512
    ↓ 加入排除集
probe_selection 128
    ↓ 加入排除集
可选：head 冻结后执行 probe_confirmation 128
    ↓ 加入排除集
bridge_dev 32
    ↓ 加入排除集并完成开发
科学冻结
    ↓
bridge_confirmation 128（此时才生成）
```

在生成 confirmation 前，排除集至少应包含：

- 上游 scorer-only 的 899 个 orbit；
- v1 dev 32 个；
- v1 confirmation 128 个；
- v1 canonical smoke 的 1 个；
- v2 probe train 512 个；
- v2 probe selection 128 个；
- 若采用，v2 probe confirmation 128 个；
- v2 bridge dev 32 个；
- v2 中任何额外人工查看或 smoke 使用的非规范 root。

不要只把 `/private/tmp` 路径写进协议。建议在 v2 包内保存一个紧凑的
`v1_exposed_orbits.jsonl`，每行只含 orbit hash 与来源；同时保留其生成脚本
或来源 manifest 摘要。这样临时目录消失后仍能复核隔离。

### 7.2 旧 v1 confirmation 的地位

旧 `data/layouts/confirmation.jsonl` 已经解盲：

- 不得进入新 probe train 或 selection；
- 不得用于选择 best step、修改 loss 或挑 seed；
- 不得与新 confirmation 合并扩大样本量；
- 可以在新 probe 完全冻结后作为 `legacy_exploratory` 诊断，但必须与 v2
  confirmation 分开报告；
- v2 正式结论只能来自新的 128-root confirmation。

## 8. 最小像素/object oracle 对照

### 8.1 它回答什么

这个对照只回答：

> 在完全不读取环境动态真值的情况下，当前 PNG 是否包含足够的确定性像素
> 证据，使一个已知渲染语义的简单解析器恢复 agent 和红蓝门状态？

它不是学习模型，也不是 JEPA 的竞争模型。

### 8.2 最小实现

解析器只接收：

- 当前 PNG；
- 所有主条件本来就精确知道的静态 `WorldSpec`；
- 固定 renderer palette/geometry。

它应：

- 用 agent 专用颜色在 49 格中定位唯一 agent；
- 在静态红/蓝门格的中心区域读取 open/closed；
- 不读取 `HiddenRuleEnvironment.state`；
- 不从真值修复解析输出；
- 把解析出的三个动态字段送进与 V-JEPA 完全相同的 bridge。

建议运行两个辅助条件：

- `pixel_full_rule`；
- `pixel_state_only`。

为保持 v1/v2 主分母完全一致，像素条件单独保存，例如：

```text
results/<stage>/main_four_conditions.jsonl
results/<stage>/pixel_oracle_controls.jsonl
```

主结果仍为 4096 行；confirmation 的像素辅助结果为
`128 roots × 4 rules × 2 conditions = 1024` 行，无 seed。

像素条件失败不应触发“模型分数不够”的性能门。但如果像素解析无法恢复一张
生成器声称可解的图，说明输入可观察性或 parser 实现存在有效性问题，应先
定位后再解释 JEPA 结果。

## 9. 开发、冻结、confirmation 与解盲顺序

### 9.1 开发阶段

1. 生成并审计 probe train/selection；若采用 probe confirmation，保证在
   head 选定后才打开其结果。
2. 提取冻结特征，训练并保存三个新 head。
3. 在 canonical smoke 上跑主四条件与像素辅助条件，只检查集成和记账。
4. 生成全新 bridge dev 32 roots。
5. 完整跑 dev，不因低分停止。
6. 只允许修复实现错误、日志遗漏和环境适配；不得根据分数增加平滑、投票、
   规则真值修复、改样本或挑 seed。
7. 若必须改变 probe 数据合同、模型、训练算法或闭环科学条件，应升级协议并
   重做 dev，而不是静默沿用 v2 名称。

### 9.2 科学冻结

在 dev 固定分母通过有效性审计后冻结：

- v2 config 与 `src/**/*.py`；
- 三个新 probe head 的身份哈希；
- probe train/selection 及任何 probe confirmation 的数据审计摘要；
- confirmation 所需的已暴露 orbit 清单身份；
- bridge dev root manifest 身份。

冻结不检查准确率，只检查协议和证据完整性。

### 9.3 confirmation 生成与运行

1. 现场复核科学冻结。
2. 现场重建完整 forbidden orbit union。
3. 使用事先登记但尚未执行的 confirmation seed 生成 128 个 roots。
4. 验证每个 root 在 C0–C3 下合法、可解、可辨识，且与全部 forbidden
   orbits 零重叠。
5. 记录 confirmation root manifest SHA。
6. 运行全部四个主条件、三个视觉 seed 和两个像素辅助条件。
7. 运行期间只查看进度、异常和样本计数，不解析中间得分。
8. 不按 seed、条件或错题重试；基础设施中断只能按固定 key 恢复缺失项，
   且不得读取已有得分来决定恢复范围。

### 9.4 固定解盲顺序

全部结果落盘后按以下顺序：

1. **身份与完整性审计**：freeze、checkpoint、probe SHA、root manifest、
   orbit 隔离、固定分母、唯一 key。
2. **轨迹审计**：真实环境 replay、frame/action/step 对齐、每步一次观察、
   成功来源。
3. **像素辅助对照**：确认输入画面和图片到符号接口可解释；不与主指标混合。
4. **符号条件**：确认环境、belief 和 planner 上界。
5. **主视觉条件聚合结果**：三个 seed 分开看 root 四规则全成功率及区间。
6. **预先登记的字段诊断**：agent、门状态、空候选、首错 step、恢复率等。
7. **事后切片**：只有在以上完成后才做，并明确标记 exploratory。

这种顺序避免先看到某个 seed 或某类错误后再改变分母、解析器或结论。

## 10. v2 代码迁移时的重点风险

从 v1 拷贝代码后应重点检查：

1. `layouts.py` 的 split 枚举、root 数和 `j05_` root ID 前缀原本硬编码；
   probe train/selection 与 v2 bridge roots 必须使用不冲突的身份。
2. v1 `generate confirmation` 只自动排除上游 scorer-only 和当前 dev；
   v2 必须额外排除 v1 dev/confirmation/smoke 与 v2 probe roots。
3. `observer.py` 和 config validator 都硬编码旧 probe seeds/hash；
   新训练完成后必须同步为新 head 哈希，并拒绝旧 head。
4. v1 freeze 主要覆盖 config 与 Python source；v2 至少要通过 config 哈希
   间接锁定新 head 与紧凑 exclusion manifest。
5. probe manifest 的独立单位是 root；不能把同 root 的六张图当六个独立
   统计样本。
6. 像素 oracle 只能得到 PNG 与精确静态地图，不能借 helper 参数顺便接触
   环境动态状态。
7. 主四条件 raw、像素辅助 raw、开发结果、confirmation 结果和事后诊断必须
   分文件保存，不能互相覆盖。

## 11. 预期结果如何解释

### 情形 A：新 probe 单帧状态和 `visual_full_rule` 明显恢复

支持“v1 的主要失败来自 probe 数据捷径”。再看 `visual_state_only`：

- 若也恢复，说明当前精确 belief 在足够准确的状态输入下可工作；
- 若 full 恢复而 state-only 仍差，才有理由单独比较概率 belief 或容错更新。

### 情形 B：平衡 probe 的 agent 准确率仍低

说明问题不再只是“从未见过普通格”。下一步应在相同数据上比较：

- 简单像素解析；
- V-JEPA 线性 readout；
- 更有容量但仍很小的 readout；
- 必要时非 JEPA encoder。

此时不能直接断言 V-JEPA latent 没有位置信息，因为线性可读性和信息存在性
仍不是同一件事。

### 情形 C：单帧读出好、full-rule 闭环仍差

优先检查分布在轨迹长度上的小误差累积、agent 位于开门格等稀有 context，
以及逐步重规划对一次错位的敏感性。不要先改隐藏规则模型。

### 情形 D：像素 oracle 也失败

优先归因于输入可观察性、PNG parser、静态坐标映射或 bridge 接口，而不是
V-JEPA。主视觉结论在该问题修复前只能有限解释。

## 12. 本地规模与时间判断

当前本地 V-JEPA runtime、source 和 checkpoint 均仍存在，可继续使用；这些
路径是运行环境记录，不是科学固定项。

按 v1 本地速度估计：

- 生成和审计 probe 数据：数分钟；
- 3840 张 train+dev 图的 V-JEPA 特征提取：约 8–15 分钟；
- 三个线性 probe：通常不足 1 分钟；
- canonical smoke 与 bridge dev：约 10 分钟；
- 128-root confirmation 四主条件：约 33 分钟；
- 像素辅助条件：远低于 V-JEPA 条件；
- 连同审计与报告，完整本地 v2 约 1–1.5 小时。

实际时间可以因 MPS 缓存和批大小变化而波动；不应把设备、batch size 或本地
绝对路径写成科学条件。

## 13. 最终建议

按上述最小版本执行，不额外加入模型比较或复杂 belief：

```text
平衡但同规模的 probe 数据
→ 同一冻结 V-JEPA 与同一线性头训练合同
→ 新三 seed probe
→ 新 dev
→ 冻结
→ 排除所有旧/训练/开发 orbits 后生成新 confirmation
→ 同四条件 + 分离保存的像素正对照
→ 固定顺序审计和解盲
```

这是对 v1 已发现失败模式的直接修复，也能给出对下一阶段最有决策价值的结果：
究竟只是读出数据有捷径，还是即使覆盖修正后，当前冻结表示和线性读出仍不足以
支撑闭环。
