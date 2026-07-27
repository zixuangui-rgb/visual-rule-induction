# 评测、统计与决策规则

## 1. 为什么不能只看“规则答案准确率”

四种规则均衡时，随机完整猜测约为 25%。但即使 Rule Exact Match 很高，模型也可能利用文件名、布局、动作模板或终帧捷径。因此主结论必须同时要求：

- 数据和任务 gates 通过；
- Normal-RGB 达到阈值；
- Normal 明显优于负对照；
- 规则在未见状态上可执行；
- LoRA 增益跨 seed 且在 group-level bootstrap 中稳定。

Rule-use probe 另外检查 Qwen 自己是否会利用显式规则；它与固定 executor 验证不同。

## 2. 主指标与组成指标

```text
Final frozen Normal-RGB Rule Exact Match:
thinking-on − thinking-off
```

主指标是在同一 32 个 final scenario group、同一 128 条 episode 上计算的
frozen thinking-on 相对 thinking-off 的配对 Rule Exact Match 差值。每条
episode 中两个字段都正确且 JSON 可解析记 1，否则记 0；先在每个 group 内
平均四配置，再计算 `thinking-on − thinking-off`，最后以 scenario group
为重采样单位报告点估计和 95% paired bootstrap 区间。

两种 frozen 单臂的 Normal-RGB Rule Exact Match 是主指标的组成指标，必须
分别报告，但任一单臂准确率本身都不是本 v3 的主指标。每个被评估的
checkpoint/mode 仍报告：

```text
correct / 128
exact_match
parse_success / 128
```

除上述主指标外，LoRA 还有一个预注册的训练比较：

```text
LoRA non-thinking − Frozen thinking-off
```

LoRA 比较的基线不得改成 frozen thinking-on，也不得从两种 frozen mode
中按 final 结果选择。

## 3. 次要指标

- JSON parse success；
- `switch_mapping` accuracy；
- `door_response` accuracy；
- C0–C3 confusion matrix；
- 每个 control 的 Exact Match；
- fixed-executor private-probe episode success（四个 probe 全对才记 1）；
- rule-use 四条件 next-state accuracy；
- completion loss（仅 dev checkpoint tie-breaker）；
- latency、输入/视觉/输出 token、峰值显存；
- thinking-on 的 `</think>` 闭合率、reasoning token 数和预算耗尽率；
- LoRA trainable 参数量、训练墙钟。

字段准确率可帮助定位失败，但不能替代固定分母的 Rule Exact Match。

### 3.1 生成证据与计分边界

G3/G3T/G4 的独立 gate validator 必须读取 attestation 实际绑定的
`processor_interface_lock.json`，以 live-tokenizer 冻结映射证明每条成功
预测的 `raw_text` 与 `answer_token_ids` 是同一 canonical completion。不能
仅验证二者各自格式正确或各自的 self-hash。

Stage A 和 Final evaluation 的执行边界不同：预测由已现场复核 Processor
lock 的 finite decoder 产生，完整 manifest 写盘后立刻在同一受信 stage
计分；Stage A 的逐臂 journal 只作中断审计，明确不是 scoring/resume source。
Stage A 成功后整个 artifact 目录（含 predictions、scores、execution order）
进入 receipt 的 tree SHA-256；Final 再从该 Stage A panel 重算 frozen 分数，
并对三个 LoRA panel 生成后立即计分，最后对 Final 整个目录写 receipt。显式
resume 必须先验证既有 receipts。也就是说，G3/G3T/G4 有独立 lock replay；
Stage A/Final 依靠 live constrained decoder、即时计分和阶段目录 receipt，
二者不能在报告里混称为同一种验证。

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
predicted rule + 4 个可达、规则敏感、未见 state/action
→ reference executor
→ 与 ground-truth executor 比较 next state
```

同一组 probe 产生两个必须分开的量：

- `private_probe_accuracy`：4 个 correctness 的平均值，只作诊断和 dev
  checkpoint tie-breaker；
- `private_probe_episode_success`：四个 probe 全对才记 1；1/4、2/4、3/4
  都记 0。这是正式 LoRA 的一致性硬门。

在当前四规则/四 probe 构造中，任何错误规则最多只能得到 2/4，因此
`private_probe_episode_success` 与 Rule Exact Match 在 episode 级数学等价。
它可以防止把部分 probe 命中冒充完整规则，但不是独立于 exact 的第六份能力
证据。补充性的“模型是否真的会使用规则”证据来自下面的 held-out Qwen
rule-use 对照，且仍只作小样本诊断。

若规则无法解析，两者都记 0。随后先形成 episode 级量，再在 scenario group
内平均四配置，并始终以 group 为统计/重采样单位。正式一致性门
“private-probe episode-success 增益 ≥10pp”不得用 per-probe accuracy
替代，也不得把它描述成独立于 Rule Exact Match 的新证据。

不能报告“512 个独立 probes”的样本量；它们仍只是 128 条 episode 内的
重复测量，正式硬门的分母是 128 个 episode。

“未见”按 `world_spec + before_state + action` 的冻结
`switchdoor-transition-input-v2` SHA-256 signature 定义。G2 必须从落盘
scorer episode、private-probe 和 rule-use 文件联结重算，正式规模的
`private_probe_history_overlap_count`、
`private_probe_duplicate_signature_count` 和
`rule_use_history_overlap_count` 必须全部为 0；这些是确定性 QC，不做显著性
检验。

## 6. Qwen rule-use probe

固定 16 条 final subset，16 个不同 group，每配置 4 条。本 v3 只对四个
non-thinking panel 运行 Qwen rule-use：frozen thinking-off 加三个 LoRA
seed。Frozen thinking-on 不再次调用 Qwen 做 rule-use；它只把 Stage A
预测规则交给固定 executor 计算 private probes。每个合法 rule-use panel
比较：

- `oracle_rule`；
- `predicted_rule`；
- `wrong_one_field_rule`；
- `no_rule`。

Wrong-rule 必须由 executor 证明会改变给定 probe 的真实 next state。Predicted-rule parse 失败在该条记 0，分母始终 16。

主要诊断：

- Oracle-rule 是否优于 Wrong/No-rule；
- Predicted-rule 的表现是否随规则读出正确性变化；
- LoRA 是否只提高规则字符串，而没有提高规则使用。

该 subset 很小，结果应报告为诊断，不应取代 frozen thinking-on/off 的配对
主指标，也不能用来替代两种 frozen 单臂的 Rule Exact Match 组成指标。

## 7. 组级 paired bootstrap

独立单位是 32 个 final scenario group。对每个 group：

1. 分别平均四配置 frozen-off/on correctness，得到 \(F^{off}_g,F^{on}_g\)；
2. 对每个 seed 平均四配置 correctness；
3. 再平均三个 seed，得到 \(\bar L_g\)；
4. Thinking 对照计算 \(T_g=F^{on}_g-F^{off}_g\)，LoRA 对照计算
   \(D_g=\bar L_g-F^{off}_g\)；
5. 用 seed `2026072420` 对 32 个 group 有放回抽样 10,000 次；
6. 每次分别计算抽样 group 的平均 \(T_g\) 与平均 \(D_g\)；
7. 对 thinking 主比较和 LoRA 训练比较分别报告 2.5% 和 97.5% percentile。

该区间反映 scenario-group 抽样不确定性，不充分反映只有三个 seed 的训练
不确定性。因此还必须分别报告三个 seed 的全部准确率、增益和范围，并附上
同时重采样三个注册 seed 与 32 个 group 的两层 bootstrap 作为探索性敏感性
分析。后者也只能描述本次三个 pilot seed，不能外推为训练随机性的总体区间。

## 8. Frozen 信号判据

对每个 frozen mode 分别判断原生视觉零训练信号，需要同时满足：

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

并且 Normal 相对上述最强强负对照的 95% paired group bootstrap 下界必须
严格大于 0。若 frozen `>=0.85`，标记 ceiling effect。此时 LoRA 提升小不能
直接解释为 LoRA 无用。

Thinking-on 只有在其对应 G4 通过、Stage A 六条件完整、平均
`on-off >=0.10`、paired group bootstrap 的 `on-off` 95% 区间下界大于0，
且 thinking-on 同时满足上述 `0.50/0.15` 信号门和 control-margin interval
下界大于0时，才可推荐给后续协议。否则只能报告未决或未观察到可靠增益。
该结论限于 deterministic greedy hard-switch，不代表官方推荐 sampling 下的
最佳性能。

## 9. LoRA 增益判据

仅当以下全部成立，才认为 LoRA 产生初步稳定增益：

1. 三个 seed 至少两个相对 frozen thinking-off 提升；
2. 三 seed平均 Normal-RGB Exact Match 增益 `>=0.15`；
3. 组级 paired bootstrap 95% 区间下界 `>0`；
4. 三 seed平均 Normal-RGB 比 Blank、Final-frame-only、Cross-episode 三项中三 seed平均后的最强者高 `>=0.15`；
5. 上述 Normal 相对最强强负对照的 paired group bootstrap 下界 `>0`；
6. 固定 128 条分母上的三 seed平均 private-probe episode success 相对 frozen thinking-off 提高 `>=0.10`；一条 episode 的四个 probe 必须全部正确才记为 1，部分正确仍记为 0。

“三 seed平均后的最强负对照”按 condition 先对每个 episode/seed 评分，再对 seed 求平均，最后从 Blank、Final-frame-only、Cross-episode 三个强负对照选择最高值。不能每条 episode 挑不同 control 拼成更强基线，也不能用 Oracle 或 Action-shuffle替代硬门。

这两个硬门的统计边界必须如实披露：

- private-probe `>=0.10` 使用固定 128 episode 上的点估计，不单独构造确认性
  置信区间；
- “最强负对照”在观察到三个冻结 condition 的均值后选出，再对选中项比较；
  bootstrap 不在每个重采样内重新执行一次最大值选择，因此没有覆盖 control
  选择本身的不确定性；
- 主 bootstrap 条件于预注册的三个 seed，只把 scenario group 当确认性抽样
  单位；seed×group 两层 bootstrap 仅为探索性敏感性分析。

因此即便全部硬门通过，结论也只能写成“本协议下的 pilot 证据”，不能写成
对任意训练随机种子或任意负对照族都成立的总体保证。

## 10. 实验有效性的前置条件

Frozen thinking-off 结果要求 G0–G3T 及其运行合同有效；frozen thinking-on
结果要求 G0–G2、G4 及其两阶段解码合同有效。Frozen-off–LoRA 比较还要求
non-thinking G5 通过。报告还必须确认：

- final 每配置 32 条；
- final 未用于调 Prompt、renderer、target 或 checkpoint；
- 所有正式模型调用均记录；
- parse、OOM、timeout 和 deviations 均保留；
- frozen-off 和 LoRA 使用相同 final、Prompt、non-thinking 解码和 scorer；
- 两种 frozen mode 的差异只有 hard switch 与预注册 reasoning 阶段；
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
- 把 4 probes、帧或四配置当独立样本；
- 删除 OOM、timeout 或格式失败；
- 用 final 选择 checkpoint；
- 用 Oracle 作为负对照；
- 从不同 checkpoint/condition 挑最好 episode 拼结果；
- 事后修改 50%、15%、10% 或 bootstrap 规则；
- 用固定 executor 成绩替代 Qwen rule-use 诊断。
