# 评测、统计与决策规则

## 1. 为什么不能只看“规则答案准确率”

四种规则均衡时，随机完整猜测约为 25%。但即使 Rule Exact Match 很高，模型也可能利用文件名、布局、动作模板或终帧捷径。因此主结论必须同时要求：

- 数据和任务 gates 通过；
- Normal-RGB 达到阈值；
- Normal 明显优于负对照；
- 规则在未见状态上可执行；
- LoRA 增益跨 seed 且在 group-level bootstrap 中稳定。

Rule-use probe 另外检查 Qwen 自己是否会利用显式规则；它与固定 executor 验证不同。

## 2. 主指标

```text
Final Normal-RGB Rule Exact Match
```

在固定 128 条 final 分母上，两个字段都正确且 JSON 可解析记 1，否则记 0。

每个 checkpoint 报告：

```text
correct / 128
exact_match
parse_success / 128
```

主比较：

```text
LoRA seed Final Normal-RGB Exact Match
-
Frozen Final Normal-RGB Exact Match
```

## 3. 次要指标

- JSON parse success；
- `switch_mapping` accuracy；
- `door_response` accuracy；
- C0–C3 confusion matrix；
- 每个 control 的 Exact Match；
- fixed-executor private-probe episode score；
- rule-use 四条件 next-state accuracy；
- completion loss（仅 dev checkpoint tie-breaker）；
- latency、输入/视觉/输出 token、峰值显存；
- LoRA trainable 参数量、训练墙钟。

字段准确率可帮助定位失败，但不能替代固定分母的 Rule Exact Match。

## 4. Controls

| 条件 | 保留 | 破坏/替换 | 诊断 |
|---|---|---|---|
| Normal-RGB | 正确帧、动作、时序 | 无 | 主条件 |
| Oracle-symbolic | 无损状态、动作 | RGB | 语言规则推理上界 |
| Blank-image | 动作与通用 Prompt | 所有图片 | 文字/模板/metadata 泄漏 |
| Final-frame-only | 末帧 | 先前帧和动作 | 静态终帧捷径 |
| Action-shuffle | 帧顺序 | 动作—transition 配对 | 是否使用动作对齐 |
| Cross-episode | 通用规则框架 | 当前 episode history | 是否使用当前证据 |

正式解释：

- Normal > Blank：视觉含增量信息；
- Normal > Final-only：历史而非终帧含增量；
- Normal > Action-shuffle：正确动作—变化配对有用；
- Normal > Cross-episode：模型依赖当前 episode；
- Oracle 高、Normal 低：视觉读取/时序对齐更可能是瓶颈；
- Normal 与负对照接近：不能声称模型理解 history。

Oracle 是有效性和诊断条件，不属于“最强负对照”。Frozen signal 和 LoRA control margin 的强负对照只取 Blank、Final-only、Cross-episode。Action-shuffle 仍然必须运行和报告，但只作为动作依赖诊断：连续帧差本身可能揭示动作效果，因此动作文字错配后仍可能残留有效视觉证据。

## 5. Fixed-executor private probes

对每条规则预测：

```text
predicted rule + 20 个未见 state/action
→ reference executor
→ 与 ground-truth executor 比较 next state
```

每个 episode score 是 20 个 probe correctness 的平均值。若规则无法解析，20 个全为 0。随后：

1. 先在 episode 内平均；
2. 再在 scenario group 内平均四配置；
3. 以 group 为统计/重采样单位。

不能报告“2560 个独立 probes”的样本量。

“未见”按 `world_spec + before_state + action` 的冻结
`switchdoor-transition-input-v1` SHA-256 signature 定义。G2 必须从落盘
scorer episode、private-probe 和 rule-use 文件联结重算，正式规模的
`private_probe_history_overlap_count`、
`private_probe_duplicate_signature_count` 和
`rule_use_history_overlap_count` 必须全部为 0；这些是确定性 QC，不做显著性
检验。

## 6. Qwen rule-use probe

固定 16 条 final subset，16 个不同 group，每配置 4 条。每个 checkpoint 比较：

- `oracle_rule`；
- `predicted_rule`；
- `wrong_one_field_rule`；
- `no_rule`。

Wrong-rule 必须由 executor 证明会改变给定 probe 的真实 next state。Predicted-rule parse 失败在该条记 0，分母始终 16。

主要诊断：

- Oracle-rule 是否优于 Wrong/No-rule；
- Predicted-rule 的表现是否随规则读出正确性变化；
- LoRA 是否只提高规则字符串，而没有提高规则使用。

该 subset 很小，结果应报告为诊断，不应取代 Rule Exact Match 主指标。

## 7. 组级 paired bootstrap

独立单位是 32 个 final scenario group。对每个 group：

1. 平均四配置 frozen correctness，得到 \(F_g\)；
2. 对每个 seed 平均四配置 correctness；
3. 再平均三个 seed，得到 \(\bar L_g\)；
4. 计算 \(D_g=\bar L_g-F_g\)；
5. 用 seed `2026072420` 对 32 个 group 有放回抽样 10,000 次；
6. 每次计算抽样 group 的平均 \(D_g\)；
7. 报告 2.5% 和 97.5% percentile。

该区间反映 scenario-group 抽样不确定性，不充分反映只有三个 seed 的训练不确定性。因此还必须分别报告三个 seed 的全部准确率、增益和范围。

## 8. Frozen 信号判据

认为存在值得继续研究的原生视觉零训练信号，需要同时满足：

```text
Frozen Normal-RGB Exact Match >= 0.50
```

并且：

```text
Frozen Normal-RGB
-
max(Frozen Blank,
    Frozen Final-frame-only,
    Frozen Cross-episode)
>= 0.15
```

若 frozen `>=0.85`，标记 ceiling effect。此时 LoRA 提升小不能直接解释为 LoRA 无用。

## 9. LoRA 增益判据

仅当以下全部成立，才认为 LoRA 产生初步稳定增益：

1. 三个 seed 至少两个相对 frozen 提升；
2. 三 seed平均 Normal-RGB Exact Match 增益 `>=0.15`；
3. 组级 paired bootstrap 95% 区间下界 `>0`；
4. 三 seed平均 Normal-RGB 比 Blank、Final-frame-only、Cross-episode 三项中三 seed平均后的最强者高 `>=0.15`；
5. 固定 128 条分母上的三 seed平均 private-probe episode score 相对 frozen提高 `>=0.10`。

“三 seed平均后的最强负对照”按 condition 先对每个 episode/seed 评分，再对 seed 求平均，最后从 Blank、Final-frame-only、Cross-episode 三个强负对照选择最高值。不能每条 episode 挑不同 control 拼成更强基线，也不能用 Oracle 或 Action-shuffle替代硬门。

## 10. 实验有效性的前置条件

Frozen 结果可解释要求 G0–G4 全通过。Frozen–LoRA 比较还要求 G5 通过。报告还必须确认：

- final 每配置 32 条；
- final 未用于调 Prompt、renderer、target 或 checkpoint；
- 所有正式模型调用均记录；
- parse、OOM、timeout 和 deviations 均保留；
- frozen 和 LoRA 使用相同 final、Prompt、解码和 scorer；
- 完成 stage 未被覆盖；
- release signature 一致。

任一必要条件失败时，应把主比较标为无效或探索性，而不是继续使用预注册成功语言。

## 11. 预先声明的结果分支

### A. Frozen 成功，LoRA 增益小

原生 VLM 已能完成简单四配置任务，可能存在 ceiling。下一步应增加机制组合、OOD shell 或匹配的 JEPA 对照，而不是继续在同一简单任务堆训练。

### B. Frozen 一般，LoRA 稳定提升

冻结视觉路径可能已有可用信息，主要缺口是语言侧任务对齐。下一步可扩展机制族 holdout，并把 `rule → prediction` 单独训练。

### C. Oracle 高，Frozen 和 LoRA RGB 低

语言规则推理链路成立，瓶颈更可能在视觉读取、跨帧对应或动作对齐。下一步先检查 renderer/多图片接口，再设计结构状态、通用 encoder 或 JEPA matched comparison。

### D. Train 高，dev/final 低

LoRA 记住了 shell、渲染或模板。下一步优先修 group split、多样性和 OOD，而不是扩大模型。

### E. Normal 与负对照接近

没有证据表明模型使用正确 history。检查泄漏、终帧、动作错配和 donor 实现。不要把高于 25% 单独写成成功。

### F. Executor probes 高，Qwen rule-use 无规则效应

规则字符串具有可执行语义，但 Qwen 自身的 `rule → prediction` 尚未建立。应独立立项，不能称为完整世界模型闭环。

## 12. 有效负结果与结论边界

只要 gates、数据、final 和执行合同有效，以下都是有价值结论：

- frozen 未观察到零训练信号；
- LoRA 未产生稳定增益；
- 视觉是主要瓶颈；
- 模型会输出规则但不会使用规则；
- 当前简单任务已经 ceiling，不适合继续投入。

负结果只约束这个 checkpoint、Prompt、数据分布与配方。它不能否定更大的原生 VLM、未来 JEPA 表示或长期 ARC-AGI-3 路线。

## 13. 严禁的分析做法

- 看 final 后改 Prompt 再跑；
- 只报告最佳 LoRA seed；
- 只在 parse 成功子集计算主准确率；
- 把 20 probes、帧或四配置当独立样本；
- 删除 OOM、timeout 或格式失败；
- 用 final 选择 checkpoint；
- 用 Oracle 作为负对照；
- 从不同 checkpoint/condition 挑最好 episode 拼结果；
- 事后修改 50%、15%、10% 或 bootstrap 规则；
- 用固定 executor 成绩替代 Qwen rule-use 诊断。
