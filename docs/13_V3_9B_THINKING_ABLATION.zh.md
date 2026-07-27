# V3：Qwen3.5-9B Thinking Hard-Switch 配对实验

## 1. 修订目的

v3 保留 v2 对遮挡、可解性、Oracle、private probes、数据隔离和组级统计的
修复，同时改变两个科学因素：

1. 正式 checkpoint 改为
   `Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a`；
2. 冻结模型增加官方 hard-switch thinking-on/off 配对比较。

目录名中的 `qwen3_5_2b` 和 `v1` 只是历史遗留，不能作为协议身份。机器身份
只能取自 `config/protocol.json`、protocol lock 和 release signature。

## 2. 研究问题

v3 分开回答：

- Frozen：同一9B checkpoint 在 thinking-on 下是否比 thinking-off 更能从
  RGB history 推断完整两字段规则？
- LoRA：语言侧 non-thinking LoRA 是否稳定优于 frozen thinking-off？

禁止把两者合并成“LoRA加thinking”的捆绑干预。

## 3. 正式实验矩阵

| 模型状态 | Thinking off | Thinking on |
|---|---:|---:|
| G3 单帧视觉 | 正式 | 不运行 |
| G3T 时序视觉 | 正式 | 不运行 |
| G4 Oracle calibration/dev | 不运行 | 正式 |
| Stage A final 六条件 | 正式 | 正式 |
| Stage A private probes | 正式 | 正式 |
| Stage A Qwen rule-use | 正式 | 不运行 |
| G5 tiny-overfit | 正式 | 禁止 |
| 三 seed LoRA train/dev/final | 正式 | 禁止 |

G0–G2 与 prepared dataset 两个模式共享。Stage A 的两个 frozen panel 必须
全部完成并封存，之后才允许任何 optimizer step。

Private probes 是把两臂预测出的规则送入同一固定 executor 重放，不增加模型
调用；因此可对两臂都计算。Rule-use 则是再次询问 Qwen 下一状态，会引入第二个
thinking 因子，本 v3 只在 frozen-off 和三个 non-thinking LoRA seed 上运行。

## 4. Thinking 解码合同

### 4.1 Thinking-off

- `enable_thinking=false`；
- `do_sample=false`、`num_beams=1`、零 retry；
- 从首个生成 token 起进入 tokenizer-exact 四候选 JSON。

### 4.2 Thinking-on

- `enable_thinking=true`；
- `do_sample=false`、`num_beams=1`、零 retry；
- 第一段在协议冻结的 reasoning budget 内自由生成；
- 必须产生闭合 `</think>`；
- 第二段保留原输入和全部 reasoning token，沿同一自回归前缀继续；
- 第二段只允许与 off 相同的四个 canonical JSON。

不得把四候选 trie 从 thinking-on 的首 token 开始，否则模型无法 reasoning。
不得删掉 reasoning 后重新发起第二次对话，不得总结、修改或把 reasoning
作为新 user message。必须区分两类失败：

- reasoning 未闭合、耗尽冻结预算或有限答案无效，是可计分的模型输出失败；
  保存原始输出与错误类型，在固定分母中计 0，不允许 retry；
- CUDA/OOM、Processor 或张量合同不兼容、模型资产损坏等基础设施错误不是
  模型答案；立即 fail closed、保留 partial attempt，不得写成一条普通错题。

Qwen 官方模型卡推荐 sampling。本协议为隔离 hard switch 而刻意固定 greedy，
所以结论只能写成“固定 greedy decoder 下 thinking-on/off 的差异”，不能写成
Qwen3.5-9B 的最佳可能能力。

## 5. Gates

- G3：只接受 clean-base thinking-off，沿用 v2 的32题和阈值；
- G3T：只接受 clean-base thinking-off，沿用 v2 的16题和阈值；
- G4：只接受 clean-base thinking-on，calibration至少15/16、dev至少58/64；
- 两种接口都必须在 MODEL_COMPATIBILITY 中通过最大9-frame smoke；
- request、processor lock 和 prediction evidence 必须绑定 thinking mode、
  reasoning budget、答案 budget 和解码策略。

G3/G3T回答基础视觉和时序读取；G4回答在允许推理时符号规则任务是否成立。
Stage A 才是 thinking hard-switch 在正式 RGB final 上的直接配对比较。

## 6. Stage A 与运行顺序

Stage A 对32个 final scenario group 的同一六条件分别运行 off/on。每个
`scenario_group × condition` 内两模式相邻，并按冻结 seed 平衡顺序：

- 一半 group：off→on；
- 一半 group：on→off。

每个 episode 使用全新上下文。两模式看到完全相同的 checkpoint、图片、动作、
Prompt、候选答案、scorer 和 recipient/donor mapping。除 hard switch 与其
预注册 reasoning 阶段外，不得改变任何因素。

## 7. LoRA 模式边界

LoRA 的 SFT 编码、G5、train、dev checkpoint 选择、final 六条件和 rule-use
全部使用 `enable_thinking=false`。Loss 仍只覆盖 assistant target JSON；
不训练、蒸馏、缓存或伪造 reasoning trace。

正式 LoRA 效应只能计算：

```text
LoRA non-thinking − Frozen thinking-off
```

禁止与 frozen thinking-on 比较成训练收益，禁止从两个 frozen mode 中按 final
结果选择较低或较高基线。若未来要训练 thinking-mode LoRA，必须另建协议并
明确 reasoning supervision、loss、预算和新的 matched baseline。

## 8. 统计与决策

独立单位仍是 scenario group。对每个 group 先平均 C0–C3：

```text
T_g = FrozenThinkingOn_g - FrozenThinkingOff_g
D_g = MeanLoRAOff_g - FrozenThinkingOff_g
```

两者分别进行32-group paired bootstrap；不得把128个 episode、多个 condition
或 thinking token 当独立样本。

报告至少包含：

- 两种 frozen mode 的六条件 exact、字段准确率和4×4 confusion；
- `T_g` 点估计和95%区间；
- 每种模式 Normal 相对最强强负对照的 margin；
- thinking close rate、budget exhaustion、reasoning/completion token和延迟；
- 每个完整四题 arm 的原子 journal；只用于中断审计，不得评分或 resume；
- 三 seed `D_g`、范围和预注册 LoRA判定；
- 所有 invalid、OOM、timeout和deviation。

只有 thinking-on 对应 gates 有效、Normal exact至少0.50、强负对照 margin
至少0.15、`on-off` 平均增益至少0.10、`on-off` paired bootstrap 下界大于0，
并且 thinking-on 相对最强强负对照的 paired margin bootstrap 下界也大于0时，
才推荐 thinking-on 进入后续协议。否则结论为未决或未观察到可靠改善。

## 9. Artifact 与迁移政策

运行前的 v3 release signature 必须绑定模型 ID/revision、chat template、
hard-switch 行为、reasoning/答案预算、mode-balanced run order 和统计定义。
运行后才产生的 raw request、raw reasoning 文本/token IDs、闭合/预算状态、
最终答案及其 token IDs、延迟和错误类型必须保存在 Stage A artifact tree，并由 Stage A
receipt 的内容哈希绑定；不得倒置时序，声称它们进入运行前 release signature。

v1结果因可解性和测量问题失效；v2只保留为修复历史。即使 v2 的确定性环境
内容与 v3 相同，也必须为 v3 重新生成/复核 prepared tree、模型资产锁、
Processor lock、gate evidence、release和formal receipts。不得把旧目录名、
旧 hash 或旧 checkpoint 当作 v3 已完成证据。
