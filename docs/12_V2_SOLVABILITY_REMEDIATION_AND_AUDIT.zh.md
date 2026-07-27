# v2 可解性修复与审计规范

> **历史文档警告（已被 v3 取代）：** 本文只记录 2026-07-27 当时的
> Qwen3.5-2B/v2 可解性修复及本地验收，不是当前服务器运行规范。当前唯一
> 有效协议是 `qwen35-9b-switchdoor-rgb-lora-thinking-ablation-v3`；执行时
> 必须以 `config/protocol.json`、`config/protocol.lock.json` 和
> `docs/13_V3_9B_THINKING_ABLATION.zh.md` 为准。v2 的模型、release、预测、
> attestation、checkpoint 和结果均不得复用为 v3 正式证据。

## 1. 为什么必须新建 v2

2026-07-27 的人工看图复核发现，v1 renderer 先画开关、再用不透明 agent
覆盖开关中心。人在单帧中无法可靠知道 agent 脚下是红开关还是蓝开关。旧
G3 却要求模型输出两个开关的坐标和 agent 坐标，并把这些字段的正确率当作
视觉能力门槛。这样存在两个严重问题：

1. 某些答案虽然保存在私有状态里，却没有充分显示在输入图片中；
2. 旧审计只验证符号状态可解和文件哈希自洽，没有证明“磁盘上的真实图片”
   与该符号状态一致并且保留了推断所需证据。

这不是可以靠改一句 Prompt 修复的小问题。v2 因而是不兼容的新协议：
v1 数据、预测、attestation、checkpoint 和结果全部禁止复用。

## 2. 本次实验仍然在回答什么

实验的主问题没有改变：先用完全冻结的 Qwen3.5-2B 原生视觉路径，从动作
对齐的 RGB history 中选择四个固定隐藏规则之一；再用只作用于语言主干的
LoRA 比较训练前后表现。本轮仍不引入 JEPA、DINO、EM、开放代码生成或视频
生成。

v2 只修复测量有效性：确保模型被问到的每一项都能从它实际收到的图片和动作
中读出，并确保保存到磁盘的图片没有与生成器真值脱钩。

## 3. renderer 修复

开关使用半径 25 的红色或蓝色圆盘，外有半径 28 的深色边框；agent 使用
半径 16 的黄色菱形和深色描边。agent 位于开关上时，四周仍保留连续的开关
颜色光环。

审计对每个正式 layout 的红、蓝开关都计算：

- 被 agent 占据时仍可见的精确颜色像素数，至少 1000；
- 相对于未遮挡开关颜色面积的可见比例，至少 0.60。

当前确定性几何的最坏值应为 1416 像素、约 0.7221。该数值必须由代码现场
重算，不能作为人工声明直接通过。

## 4. 三种可解性必须分开

### 4.1 符号可解

对每条 history 穷举 C0–C3，通过固定 executor replay。与完整符号状态序列
一致的规则必须恰好一个。

### 4.2 可见输入可解

对四条 counterfactual rule 分别执行并用冻结 renderer 生成完整 RGB history。
与金标准 RGB 字节序列完全一致的规则也必须恰好一个。此外，每条 episode
必须分别具有：

- 改错 `switch_mapping` 后会改变可见帧的 witness；
- 改错 `door_response` 后会改变可见帧的 witness。

所有公开的“图片序列 + 动作序列”还必须不存在跨标签碰撞。

### 4.3 评测可解

G3 不再要求恢复任意物体坐标，只回答当前图片中与后续规则推断直接相关且
可见的三个字段：

```json
{"agent_on_switch":"red","red_door":"open","blue_door":"closed"}
```

32 张 G3 图片来自 32 个独立 layout，与正式 calibration/train/dev/final
全部不相交；红/蓝脚下开关及四种门状态组合严格平衡。

新增 G3T：16 个独立 layout，每题恰好三帧和两个动作。每题包含一个移动
transition 和一个门变化 transition，且两种先后顺序平衡。输出两个有序
transition 的 `agent_moved`、`red_door_change`、`blue_door_change`。它专门
检查多帧顺序和动作—帧对齐，防止“单帧能看懂”被误当作“history 能读懂”。

## 5. 磁盘语义绑定

prepared release 的审计不能只重新计算 manifest 中已有的哈希。v2 对每个
文件执行以下独立重建：

1. 由 protocol seed 重新生成正式 scenario group；
2. scorer episode 必须逐字段等于重新生成的 episode；
3. 由 `world_spec + symbolic state + locked renderer` 重新产生 RGB 与 PNG；
4. 实际 PNG 字节、pixel SHA-256、PNG SHA-256 必须全部匹配；
5. public frame 顺序必须与 action 顺序一一对应；
6. perception 和 temporal fixture 也执行同样的重渲染；
7. public 图片目录中不得有缺失文件或孤儿文件。

因此，攻击者即使同时替换图片并重算 artifact manifest，也不能让错误图片
通过语义审计。

## 6. Oracle 修复

Oracle 输入必须包含完整 `world_spec`、完整状态序列和动作序列。仅有坐标状态
而没有墙、开关和门位置不能定义 executor，也不能证明规则唯一。

磁盘审计会重新解析 Oracle，调用 `compatible_rules`，要求结果恰好等于该
episode 的真实规则。任何缺字段、错 layout、错帧序或跨 episode 拼接都失败。

## 7. 输出和请求绑定

规则推断、G3 和 G3T 都使用 tokenizer-exact 的有限候选解码：

- 规则：4 个合法 JSON；
- G3：12 个合法 JSON；
- G3T：324 个合法 JSON。

启动 generation 前必须证明所有候选字符串能被当前 tokenizer 精确
round-trip，最长候选加 EOS 不超过该任务独立的 token budget。模型不能输出
候选集合以外的文本。

评分门禁不信任 prediction 中自带的 request hash。它从 prepared release
重新读取冻结 Prompt、公开 manifest 和图片绝对路径，重新构造完整 request，
再与 prediction 中保存的 request 做 canonical byte comparison。这样可阻止
“Prompt/图片被替换后再重算自哈希”的伪证据。

## 8. 门槛

G3 共 32 题：

- parse 至少 31；
- 三个字段各至少 30；
- 三字段联合 exact 至少 29。

G3T 共 16 题、32 个 transition slot：

- parse 至少 15 题；
- 三个 transition 字段各至少 30/32；
- 两个 transition 全部联合 exact 至少 14/16。

边际字段分数不能替代联合 exact。例如让三种字段各错在不同题上，可能使每个
字段都过线但整题正确数不足；这种情况必须失败。

## 9. private probes

每条 episode 使用 4 个而不是 20 个 private probe。每个 probe 的 before
state 必须从该 world 的初始状态可达、未终止，动作必须是作用于开关的
`INTERACT`，且至少两条合法规则会产生不同 next state。

四个 probe 作为同一 episode 的重复测量，不是四个独立样本。选择器穷举候选
子集并要求：

- 任意两条规则至少在 2 个 probe 上结果不同；
- 任意错误规则最多答对 2/4；
- probe 的 state/action 输入签名与可见 history 严格不相交。

4 个 probe 已足以区分固定四规则，减少它们不会削弱本 MVP 的诊断结论，也
避免把大量相关 probe 误当成样本量。

## 10. split 与统计

正式独立单位始终是 scenario group。切分同时平衡 template、首个开关颜色、
移动方向和 action trace；每个 split 内每个离散水平的计数范围不超过 1。

最终 LoRA 对 frozen 的比较必须按相同 scenario group 配对。三个训练 seed
只支持“本次三个注册 pilot seed”的结论，不冒充更大训练随机性总体。正式
报告必须同时给出：

- frozen exact 的 group bootstrap 区间；
- 每个 seed 的 paired LoRA−frozen 区间；
- 与最强负对照 margin 的 paired 区间；
- seed 与 group 两层重采样的探索性汇总。

任何显著性叙述都不能把同组四条 episode、同 episode 四个 probe 或多个训练
seed 当作彼此独立观测。

## 11. Prepared 复用与冻结链路

“数据目录的 protocol ID 看起来一样”不足以证明它属于当前实验。每次新生成
或复用 prepared tree 时，都必须三方核对以下内容：

1. 当前 checkout 中 13 份 protocol/lock/renderer/schema/provenance/prompt
   科学输入的实际字节；
2. prepared tree 的 `locks/` 下对应副本；
3. dataset manifest 记录的逐文件 SHA-256。

路径集合必须完全相等，且每个副本逐字节相同。这样即使旧数据沿用同一
protocol ID，或有人更新 manifest/artifact hash，也不能把旧 Prompt、
renderer 或 schema 冒充为当前数据。

G3/G3T/G4 stage receipt 必须直接绑定四份原始 prediction 文件、attestation
和 backend report，不能只绑定汇总 attestation。进入 `FREEZE_RELEASE` 时还要
现场再次从 prepared tree 与这四份原始 prediction 重算 G0–G4（含 G3T），并
核对 evidence 路径和哈希；任一 prediction 在 attestation 生成后发生变化，
freeze 必须失败。

`MODEL_COMPATIBILITY` 不仅离线构造三个有限候选 trie。它还必须用协议最大
8-action/9-frame 输入真实调用一次 Hugging Face `generate`，并通过
`allowed_completions` 实际走规则的四候选约束解码。G3 与 G3T 的 12/324
候选也要在同一现场 tokenizer 上完成无碰撞、round-trip 和 token-budget
预检。

## 12. 必须存在的失败注入

发布前测试至少主动制造并确认拒绝以下错误：

- 遮住开关颜色使可见比例低于门槛；
- 图片换成另一状态，同时重算图片哈希和 artifact manifest；
- 普通 history 交换两帧；
- temporal fixture 交换帧或动作顺序；
- Oracle 删除或替换 `world_spec`；
- prediction 替换 Prompt、图片路径或候选集合后重算 request hash；
- attestation 生成后再篡改任一原始 prediction；
- 复用与当前 Prompt/renderer/schema 字节不一致的旧 prepared tree；
- G3/G3T 边际字段过线但联合 exact 不过线；
- split 泄漏或 nuisance 不平衡；
- probe 使用不可达状态、与 history 重叠或不能区分规则。

只有正向全量审计和上述反向测试都通过，才能称 v2 数据准备与本地无模型门禁
通过。真实 Qwen/CUDA/LoRA 结论仍必须在服务器运行后填写，不能由本地测试
推断。

## 13. 2026-07-27 最终本地验收记录

以下记录只证明当前 checkout 的确定性数据、门禁、评分和服务器交接代码，
不构成真实 Qwen、CUDA、G3/G3T/G4、Stage A 或 LoRA 结果。

- `python3 -m unittest discover -s tests -p 'test_*.py' -v`：
  155/155 通过，用时 901.813 秒；
- `compileall`、全部 shell `bash -n`、`git diff --check`、mock smoke 和
  protocol/provenance validate 均通过；
- 正式规模数据在两个全新目录中独立生成，随后执行 `diff -qr`，3,220 个
  实际文件逐字节完全一致；
- 两份数据均为 116 scenario groups、464 episodes、3,088 正式 RGB frames、
  32 perception fixtures、16 temporal fixtures/48 temporal frames、464
  Oracle rows 和 1,856 private probes；
- 464 条 history 的符号唯一规则和 RGB 唯一规则均为 464/464；
  mapping/response 可见 witness 各 464/464，跨标签公开输入碰撞为 0；
- 开关被 agent 占据后保留 1,416/1,961 个纯色像素，可见比例
  0.7220805711；人工复核红、蓝 halo 以及开/关门样例均清晰可见；
- 13 份 prepared 科学输入均完成当前 checkout、`locks/` 副本和 dataset
  manifest 的三方一致性验证；
- private probes 的 history overlap、duplicate、unreachable 和
  rule-insensitive 均为 0；每个错误规则最多通过 2/4 probes。

冻结哈希：

| Artifact | SHA-256 |
|---|---|
| protocol source | `4a88cf5d997d13f2eaa3afce02119b5824110bba778bbd4cbfa0a848b8e08439` |
| dataset semantic | `28e0101559655e799d72dc339da811b4b5296a1161588b297e7331922cb9c686` |
| dataset manifest | `f9e000c8ee82fec883200b99c9a080d9aef18b34cc7ec0387934987d0c235acb` |
| artifact manifest | `b068acddc7a05f82644966b124d5a087e1d46effa421e39c24d8762a2b0a93dd` |
| prepared-tree report | `0b94cf94cd1ad0a1415e6973f82f6eeb6bf27243f44618925cbb866c8e16ccc7` |

artifact manifest 记录 3,219 个被哈希文件；目录中的第 3,220 个文件是
不能递归哈希自身的 `artifact_manifest.json`。

三轮独立只读审查分别覆盖可解性、评分统计和 protocol/release 链路；修复
过程中还由真实定向测试发现并修正一次 G2 prepared-report schema 白名单漏
同步。最终复跑后未发现剩余本地 release blocker。

仍必须在服务器现场验证：精确 Qwen revision 与 Processor、CUDA/BF16、
9-frame visual tensor、真实 constrained generation、显存/吞吐、LoRA
注入/训练/重载以及所有正式模型分数。服务器结果未产生前，仓库状态只能称
为“v2 本地无模型验收通过，真实实验未运行”。
