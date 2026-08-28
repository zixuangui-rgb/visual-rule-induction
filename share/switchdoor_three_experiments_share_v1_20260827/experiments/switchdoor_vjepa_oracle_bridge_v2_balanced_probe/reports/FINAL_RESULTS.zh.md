# J0.5 v2 本地重跑最终报告

## 1. 最短结论

J0.5 v2 已在本地完整运行，结果有效。

本轮只更换了 probe 的状态采样组件，核心目标是移除旧数据中的结构捷径：
v1 的 train/selection 图片里，agent 100% 位于红开关或蓝开关上；v2 让
agent 同时覆盖普通格、红开关和蓝开关。与此同时，v2 还把四种红蓝门状态
组合的边际频数从 v1 的 `1:2:2:1` 调整为 `1:1:1:1`。V-JEPA、特征层、
池化、线性头容量、损失、优化器、训练步数、seed 和闭环算法均保持不变。

冻结后的结果是：

- 新 probe 在 1024 张全新静态确认图上的 agent 定位为 **100%**；
- 新 probe 的七字段整状态 exact 为 **91.70% / 98.73% / 97.46%**；
- 相同图片上的旧 probe 整状态 exact 只有
  **53.22% / 47.85% / 53.61%**；
- 新旧配对提升为 **+38.48 / +50.88 / +43.85 个百分点**，三个
  root-bootstrap 95% 区间都不跨 0；
- 正式 128-root 闭环确认中，视觉已知规则条件有
  **127/128、128/128、127/128** 个 root 在 C0–C3 全部成功；
- 视觉自主辨识规则条件有
  **123/128、127/128、125/128** 个 root 在 C0–C3 全部成功。

因此，结果强烈支持 v1 的主要失败与 probe 状态采样捷径有关，并且该问题已被
本轮平衡采样方案修复：

> 冻结 V-JEPA 表征并没有缺失 agent 位置；旧线性 probe 是被训练数据中的
> “agent 必在开关上”捷径带偏了。

但这不是严格的“只改变 agent 位置覆盖”消融，因为门状态边际也同时被均衡。
因此本实验可以归因到“平衡状态采样修复”，不能进一步声称门状态重平衡对结果
完全没有贡献。

这仍不代表 JEPA 已经学会隐藏规则或世界动力学。本轮的 V-JEPA 只负责读取
当前画面的状态；规则辨识和规划仍由精确符号候选、固定执行器和 BFS 完成。

## 2. 本轮究竟改变了什么

### 2.1 唯一有意改变的训练组件

probe train 和 selection 仍复用 v1 上游相同的 512/128 个静态 root，每个
root 仍为 6 张图，总数仍为 3072/768。改变的是状态采样组件，其中包含两个
相关联的变化：

| 每个 root | v1 | v2 |
|---|---:|---:|
| agent 在普通格 | 0 | 4 |
| agent 在红开关 | 3 | 1 |
| agent 在蓝开关 | 3 | 1 |
| 总图片数 | 6 | 6 |

四张普通格图片分别绑定门状态 `00/01/10/11`；两张开关图片的门状态按 root
循环，使四种门状态在整个 split 精确平衡。

实际 train 门状态组合频数为：

| 门状态（红、蓝） | v1 | v2 |
|---|---:|---:|
| `00` | 512 | 768 |
| `01` | 1024 | 768 |
| `10` | 1024 | 768 |
| `11` | 512 | 768 |

v1 的六张图来自原有轨迹状态，v2 的六张图是按上述合同合成采样。因此，本轮
严格固定的是“除状态采样组件以外的模型与训练流程”，而不是让新旧训练集的
每个输入边际都完全一致。

### 2.2 保持不变

- encoder：`facebookresearch/vjepa2_1_vit_base_384`；
- source commit：
  `204698b45b3712590f06245fbfba32d3be539812`；
- checkpoint SHA-256：
  `848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d`；
- 896px salient renderer、384px 模型输入；
- 24×24 patch token，经 CPU adaptive average pool 到 7×7；
- float16 特征缓存；
- `Linear(768, 7)`，共 5,383 个可训练参数；
- 五项交叉熵、AdamW、学习率 0.03、weight decay 0.0001；
- 200 steps，每 10 steps 在 selection 上检查；
- 三个 seed：2026072901、2026072902、2026072903；
- 每个 seed 以 root-macro 七字段 `state_exact` 选 step，并列取最早 step；
- 四个闭环条件、64 动作预算、精确候选规则更新和确定性 BFS；
- 三个视觉 seed 分开报告，不投票、不按确认集选最好 seed；
- 无性能硬门。

## 3. 数据、冻结与信息隔离

### 3.1 Probe 数据

| split | roots | 每 root 图片 | 总图片 | 信息角色 |
|---|---:|---:|---:|---|
| `probe_train` | 512 | 6 | 3072 | 优化权重 |
| `probe_selection` | 128 | 6 | 768 | 选择固定 step |
| `probe_confirmation` | 128 | 8 | 1024 | 冻结后一次性确认 |

静态 confirmation 每个 root 额外包含 agent 站在打开红门、打开蓝门格的两张
图。所有 4864 张图都通过确定性 renderer 像素审计；三个 split 的 root、
可见布局 orbit 和 PNG 均零重叠。

### 3.2 闭环数据

| stage | roots | 固定原始行数 | 用途 |
|---|---:|---:|---|
| canonical smoke | 4 | 128 | 接口集成检查 |
| dev | 32 | 1024 | 实现有效性开发 |
| confirmation | 128 | 4096 | 正式证据 |

每个闭环 root 都运行 C0–C3，且在四条规则下可解、可辨识。正式 confirmation
排除了：

- 上游所有 scorer-only 布局；
- v1 dev 和 v1 confirmation；
- v2 dev；
- v2 静态 probe confirmation。

生成时的 forbidden full-orbit union 为 1219。事后还以忽略未渲染
`agent_start` 的可见布局 orbit 复核：静态 probe confirmation、bridge dev
和 bridge confirmation 三者交集均为 0。

### 3.3 冻结

dev 完成并审计后才建立科学冻结，随后才生成两个 confirmation：

```text
probe 训练与 selection
→ 32-root bridge dev
→ config + src 科学冻结
→ 生成静态 probe confirmation
→ 生成闭环 confirmation
→ 解盲和分析
```

科学冻结 bundle SHA-256：

```text
508b3b1f5b766ba33b8ee3693e6f809067a11d25012cb7c7fce63679e02c66e1
```

## 4. Probe 训练结果

三个 seed 都完整跑满 200 steps；selection 只负责保存首次达到最高分的 step，
不决定后续实验是否继续。

| seed | 保存 step | train 整状态 exact | selection 整状态 exact | 训练秒数 |
|---:|---:|---:|---:|---:|
| 2026072901 | 30 | 99.80% | 100% | 7.23 |
| 2026072902 | 50 | 100% | 100% | 7.11 |
| 2026072903 | 40 | 99.93% | 100% | 6.93 |

selection 的 100% 不是最终证据，因为它参与了 checkpoint 选择。

## 5. 冻结后静态配对结果

下面是在同一批 1024 张 confirmation 图片、同一冻结 V-JEPA 特征上，新旧
head 的直接配对比较。独立统计单位是 128 个 root。

| seed | 新 agent exact | 旧 agent exact | 新七字段 exact | 旧七字段 exact | 新减旧 | 95% root-bootstrap CI |
|---:|---:|---:|---:|---:|---:|---:|
| 2026072901 | 100% | 54.69% | 91.70% | 53.22% | +38.48pp | [35.35, 41.41]pp |
| 2026072902 | 100% | 51.86% | 98.73% | 47.85% | +50.88pp | [48.05, 53.91]pp |
| 2026072903 | 100% | 54.98% | 97.46% | 53.61% | +43.85pp | [41.50, 46.19]pp |

旧 probe 在普通格上的 agent exact 只有 13.67%、9.77%、14.45%；新 probe
在普通格、开关格和门格三个切片上的 agent exact 都为 100%。这正好命中 v1
发现的失败机制。

新 head 的严格七字段 exact 仍不是全部 100%，误差主要来自个别静态开关或门
位置。闭环按协议精确读取静态 `WorldSpec`，只使用视觉 head 提供 agent 位置
和红蓝门状态；因此这些静态位置预测只作诊断，不能被解释为闭环使用了视觉
真值修复。

## 6. 正式闭环 confirmation

### 6.1 主指标

主指标是：同一 root 在 C0–C3 下是否全部满足该条件的成功定义。

| 条件 | seed | 四规则全成功 root | 95% CI | episode 环境成功 | 规则 exact |
|---|---:|---:|---:|---:|---:|
| symbolic full | — | 128/128，100% | [100, 100]% | 512/512，100% | — |
| symbolic state-only | — | 128/128，100% | [100, 100]% | 512/512，100% | 512/512，100% |
| visual full | 2026072901 | 127/128，99.22% | [97.66, 100]% | 510/512，99.61% | — |
| visual full | 2026072902 | 128/128，100% | [100, 100]% | 512/512，100% | — |
| visual full | 2026072903 | 127/128，99.22% | [97.66, 100]% | 510/512，99.61% | — |
| visual state-only | 2026072901 | 123/128，96.09% | [92.19, 99.22]% | 503/512，98.24% | 504/512，98.44% |
| visual state-only | 2026072902 | 127/128，99.22% | [97.66, 100]% | 511/512，99.80% | 512/512，100% |
| visual state-only | 2026072903 | 125/128，97.66% | [94.53, 100]% | 506/512，98.83% | 506/512，98.83% |

三个视觉 seed 都独立给出很高的确认结果；这里没有把 seed 2026072902 选成
“最终模型”，也没有对三个 seed 投票。

### 6.2 动态视觉读取

| 条件 | seed | agent exact | 动态三字段 root-macro exact | 非法视觉状态 |
|---|---:|---:|---:|---:|
| visual full | 2026072901 | 100% | 99.49% | 0% |
| visual full | 2026072902 | 100% | 100% | 0% |
| visual full | 2026072903 | 100% | 99.49% | 0% |
| visual state-only | 2026072901 | 100% | 99.75% | 0% |
| visual state-only | 2026072902 | 100% | 99.98% | 0% |
| visual state-only | 2026072903 | 100% | 99.83% | 0% |

`visual_full` 的 seed 1/3 micro 动态 exact 为 96.17%，低于 root-macro
99.49%，是因为同一个失败 root 在 64-step 动作耗尽过程中重复产生了许多
门状态错误。root 是预先定义的独立单位，所以主描述使用 root-macro，但两种
汇总都保留在原始分析中。

### 6.3 剩余失败

4096 行中共有 20 个条件失败行：

- visual full：seed 1/3 各 2 行，均为同一 root 的 C2/C3 动作耗尽；
- visual state-only：seed 1 为 9 行、seed 2 为 1 行、seed 3 为 6 行；
- state-only 失败均记录为 `inconsistent_observation`；
- 所有失败轨迹的 agent 位置都正确；
- 剩余动态错误只涉及稀有的红门或蓝门状态误读，通常出现在
  `after_door_change`，少数在 `just_left_switch` 或普通格。

这说明 v1 的 agent 定位主瓶颈已经消失。现在剩余的是低频门状态错误，以及
确定性候选删除会把一次状态误读放大成整条 episode 失败。

## 7. 与 v1 的关系

v1 正式 confirmation 的视觉主指标为：

- visual full：13.28%、13.28%、15.63%；
- visual state-only：2.34%、1.56%、2.34%。

v2 分别提高到 99.22%–100% 和 96.09%–99.22%。

但 v1 与 v2 的闭环 confirmation 必须使用不同 roots，因为 v1 confirmation
已经解盲，所以这组跨版本数字是非配对背景比较，不能单独承担因果归因。

更强的归因证据来自第 5 节：在完全相同的 v2 静态 confirmation 图片和特征
上，旧 head 仍然复现普通格 agent 崩溃，新 head 则达到 100%。结合 encoder、
head 容量、优化器、训练量和 seed 全部固定，证据支持“平衡状态采样组件修复
使 readout 恢复”。这能定位到训练数据分布，但不能在本实验内部继续拆分
“普通格 agent 覆盖”和“门状态边际均衡”各自贡献了多少。

## 8. 可以与不可以得出的结论

### 8.1 证据支持

1. 结果强烈支持 v1 的主要失败来自 probe 训练数据捷径，而不是 agent 状态在
   V-JEPA 表征中完全不可读。
2. 对当前 Switch-Door renderer，冻结 V-JEPA 2.1 的 7×7 pooled patch
   表征足以被同容量线性头读出闭环需要的动态状态。
3. 修复状态采样（补足普通格 agent 覆盖并均衡门状态）后，固定的符号候选
   规则更新可以从视觉状态历史可靠地恢复 C0–C3，并完成任务。
4. 确定性 belief 在感知近乎完美时可工作，但会放大偶发门状态错误。

### 8.2 证据不支持

1. 不能说 JEPA 已经学到动作条件动力学；本轮没有训练
   `(state, action, history) → next latent` predictor。
2. 不能说 V-JEPA 自己推断了隐藏规则；规则空间、转移执行器和 BFS 都是人工
   给定的符号模块。
3. 不能说已经实现视频到代码、EM、BoLT 或 latent program induction。
4. 不能把一个小型合成 Switch-Door 结果外推到 ARC-AGI-3。
5. 不能根据 confirmation 选择 seed、修改 probe，再把同一 confirmation
   当作新的确认结果。

## 9. 对下一步的含义

J0.5 的问题已经解决到足以进入下一阶段，不需要继续把静态 readout 调到
100% 才能前进。

如果目标只是推进系统，当前证据足够进入 J1；如果将来需要发表“提升只来自
agent 位置覆盖”的窄因果结论，再补一个很小的 matched-door-schedule 对照：
保留 v1 的 `1:2:2:1` 门状态频数，只把 agent 从开关扩展到普通格。这个补充
对照不是当前工程推进的前置门槛。

推荐下一步是 J1：

```text
support history 的冻结 V-JEPA 状态 + actions
→ 小型 history-conditioned action predictor
→ 预测一个未见 query action 的 next latent / next state
```

J1 应继续使用当前 observer 作为固定状态读取器，并加入：

- 正常 history；
- no-history；
- action-shuffle；
- cross-rule history；
- 一步和两步 next-state exact；
- 规则 history 换掉后，预测是否按 donor rule 改变。

这一阶段才真正开始验证 JEPA 的“世界模型”作用。当前低频门状态错误可以作为
J1 的已知观测噪声单独报告；不要回头用已解盲 confirmation 调当前 probe。

## 10. 有效性与文件身份

- 正式 confirmation：4096/4096 行；
- confirmation 审计：PASS；
- 性能硬门：无；
- 最终源码/合同测试：50 passed；
- `compileall`：PASS；
- confirmation root manifest SHA-256：
  `6c53f1a5888e68742ecc9a466964c55946ef7916819d34b955c688bd064758cf`；
- confirmation raw SHA-256：
  `b05df6d0c602848a839be240c5212488d5dc83822085f08a2521abb58d15482d`；
- confirmation audit SHA-256：
  `9428f7c5e61f7d499697934089d62f721be6abdf0ae4c1f3117d20d608497850`；
- confirmation analysis SHA-256：
  `9dda4d78a1190d1949ead610c33720482e97f860a8cd8c8abc6b31acc0c9b2b0`。

原始证据分别保存在：

- `results/probe_training/probe_confirmation/summary.json`；
- `results/confirmation.jsonl`；
- `reports/audits/confirmation.json`；
- `reports/analysis/confirmation.json`；
- `reports/POSTHOC_DIAGNOSTICS.json`。
