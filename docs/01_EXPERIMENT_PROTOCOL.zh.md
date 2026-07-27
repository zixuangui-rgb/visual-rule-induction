# 完整实验协议

## 1. 研究问题与最小因果比较

本实验回答三个主问题：

**RQ1，冻结裸测：** 完全不训练的 Qwen3.5-9B 能否根据按动作对齐的 RGB history，在四个已知候选中选出唯一隐藏规则？

**RQ2，Thinking 配对：** 在同一 checkpoint、输入、Prompt、greedy decoder
和 scorer 下，官方 hard-switch thinking-on 是否优于 thinking-off？

**RQ3，LoRA 增益：** 当视觉 encoder、视觉连接路径、embedding 和 output
head 都冻结，且训练/dev/final 均使用 non-thinking 时，语言主干 LoRA 能否
相对 frozen thinking-off 提高同一 final holdout 上的规则 Exact Match？

```text
冻结模式效应：frozen thinking-on − frozen thinking-off

训练效应：LoRA non-thinking − frozen thinking-off
```

两个比较不能混用。LoRA 的基线预先固定为 frozen-off，不能从两种 frozen
mode 中择低或择优。LoRA 成功只表示冻结视觉路径中已有信号可被语言侧轻量
适配更好利用，不表示视觉 encoder 被训练或改进。

## 2. 实验单位和设计

一个 scenario group 固定地图、对象位置、agent 起点、动作模板、renderer 和全部与规则无关的因素。在同一 shell 上分别运行 C0、C1、C2、C3，得到四条配对 episode。

实验单位定义如下：

| 层级 | 角色 |
|---|---|
| frame | episode 内的重复观测，不独立 |
| private probe | episode 内的重复行为测量，不独立 |
| episode | 一次模型规则输出 |
| scenario group | 数据生成、切分、bootstrap 的独立单位 |
| LoRA seed | 训练随机性的重复单位 |

规则配置在每个 group 内完整配对，因此每个 split 的四种标签天然严格平衡。整个 group 必须进入同一个 split。任何一条 episode 失败时，整个 group 作废，不能只替换其中一条。

## 3. 数据规模

| 数据部分 | group | episode | 用途 |
|---|---:|---:|---|
| perception fixtures | 不适用 | 32 张单帧 | 只检查 renderer 与视觉读取 |
| calibration | 4 | 16 | Pipeline、Prompt、解析、G4 |
| train | 64 | 256 | LoRA 训练 |
| dev | 16 | 64 | Oracle 门和 checkpoint 选择 |
| final | 32 | 128 | 一次性主比较与对照 |

这是一项工程可行性 pilot。它不以总体外推或精确效应估计为目标。报告必须同时给出 group 和 episode 数。

## 4. 变量

### 4.1 固定因素

- 模型 ID 与 revision；
- Processor 和 chat template；
- BF16、无量化；
- renderer 与图片规格；
- Prompt、输出 Schema 与严格 parser；
- 数据生成器、split 和 final manifest；
- 解码参数；
- LoRA 数值配方、target-policy 和 seeds；
- controls、private probes 与 rule-use subset；
- 指标、门槛、bootstrap 与 checkpoint 选择规则。

### 4.2 主要干预

- `frozen_thinking_off`；
- `frozen_thinking_on`；
- `lora_seed_2026072411`；
- `lora_seed_2026072412`；
- `lora_seed_2026072413`。

### 4.3 输入条件

- `normal_rgb`；
- `oracle_symbolic`；
- `blank_image`；
- `final_frame_only`；
- `action_shuffle`；
- `cross_episode`。

负对照与 Normal 必须从同一批 final episode 派生，不能重新采样另一批场景。

## 5. 预注册执行状态机

仓库内 `switchdoor_mvp.reference_adapter:build_handlers` 是本状态机的推荐标准
实现，覆盖以下全部 12 个 stage；服务器环境只通过配置、外层 scheduler 或
冻结源码的环境 hook 接入。详见 `10_REFERENCE_ADAPTER.zh.md`。

### 5.1 STATIC_CHECKS

目标是证明当前 checkout 的静态合同一致：

- protocol 和 server config Schema 可验证；
- Prompt 和输出 Schema 存在；
- 单元测试、文档合同检查和 mini pipeline 通过；
- protocol 绑定的仓内 `docs/PROVENANCE_AND_DECISIONS.zh.md` 路径与
  SHA-256 都和当前独立 checkout 相符；
- 原始会议纪要和早期计划不属于服务器运行输入，代码不得尝试读取；
- 代码没有把科学字段硬编码成另一套值。

静态失败不能通过跳过测试进入服务器运行。

### 5.2 SERVER_PREFLIGHT

只核实环境，不接触 final 结果：

- Python、PyTorch、CUDA、driver、GPU、BF16；
- 本地模型权重与 revision；
- cache、prepared、runs 的可读写性和空间；
- 网络只在 preparation 阶段按配置使用；
- 正式阶段可离线；
- 生成稳定 environment lock，绑定依赖、CUDA/driver、BF16、GPU 能力与
  runtime 配置，但排除节点 UUID/GPU 逻辑编号；
- 记录后续现场吞吐估时仍为 `CHECK_REQUIRED`；preflight PASS 不冒充 benchmark。

服务器信息未知，因此这里允许环境适配；具体规则见 `05_SERVER_HANDOFF_AND_RUNBOOK.zh.md`。

### 5.3 MODEL_COMPATIBILITY

在非 final fixture 上验证：

1. 单图片输入；
2. 多图片按顺序输入；
3. 图片与动作交错；
4. 固定 JSON 输出；
5. BF16 forward；
6. 协议最大输入的 8 action/9 frame BF16 smoke，并要求
   `image_grid_thw.shape == (9, 3)`；
7. LoRA target discovery 与注入 smoke，不执行 optimizer step。

Adapter smoke 使用一次性进程。进程销毁后才能进入数据准备和 Stage A。

兼容性通过后、Stage A 前只允许在非 final 的最大 9-frame fixture 上测 20 次
frozen inference；不得为了估时预跑 LoRA optimizer。训练吞吐只能在 Stage A
receipt 完成以后，从正式 G5 的前 50 step 计时获得，不能额外增加一轮训练。

### 5.4 PREPARE_DATA

按 protocol seeds 生成 116 个 scenario group、464 条 episode、32 张独立
perception fixture 与 16 组三帧 temporal fixture，写入内容寻址的 prepared
release。生成器还要冻结：

- public manifests；
- trainer-only labels；
- scorer-only labels、symbolic traces 与 private probes；
- control donor maps；
- rule-use 16 条 subset；
- split、run order 和 hashes。

正式数据不要求提交 Git，但 release signature 必须唯一绑定所有内容。

### 5.5 G0–G2

**G0 环境与 replay**

- reference executor 单元测试通过；
- 同一 seed 重放状态和图片 hash 相同；
- 四种配置数量严格平衡；
- ground-truth rule 在 private probes 上全对。

**G1 唯一可辨识**

每条 episode 的相同初态和动作在 C0–C3 下穷举重放，完整 state trace 必须恰好匹配一个规则，要求 100%。

**G2 泄漏、split 与捷径审计**

- opaque 文件名；
- 图片无 metadata；
- Prompt 不含答案、seed 或 split；
- group 不跨 split；
- disjoint keys 不跨 split；
- history 长度、动作数、模板和终端状态不编码标签；
- controls 的 corruption 真正发生且 donor 映射合规。

### 5.6 G3、G3T 与 G4

**G3 单帧视觉校准（thinking-off）**

使用 32 张独立 layout：16 张把 agent 放在红开关上，16 张放在蓝开关上，
并平衡四种门状态。renderer 必须让被 agent 占据的开关颜色仍至少可见
1000 像素且比例至少 0.60。只评分三个直接可见且与正式任务相关的字段：
`agent_on_switch`、`red_door`、`blue_door`。parse 至少 31/32，各字段至少
30/32，三字段联合 exact 至少 29/32。若失败，只允许在
calibration 阶段调整 renderer 或等价输入接口；改动后所有受影响数据和
gates 必须重建。

**G3T 三帧时序校准（thinking-off）**

使用 16 个与正式数据及 G3 都不相交的 layout；每题三帧、两个动作，恰好
包含一次移动和一次门变化，并平衡两种先后顺序。三个 transition 字段各至少
30/32，联合 exact 至少 14/16，parse 至少 15/16。

**G4 Oracle-symbolic（thinking-on）**

给同一 Qwen 无损符号 history 和动作，但不提供规则答案。要求 calibration `≥15/16`，dev `≥58/64`。失败说明任务说明、序列化、解析或语言推理链路尚不可靠，不能把 RGB 失败归因于视觉。

G0–G4（含 G3T）attestation 必须由 reference adapter 或 `build-gate-attestation` 从
prepared tree 与原始 G3/G3T/G4 prediction evidence 生成，不允许人工填写 PASS、
计数或分母。Freeze 时还会独立重算一次。

G3/G3T/G4 prediction evidence 必须来自精确 model ID/revision 的 Hugging Face
clean base，并证明无 adapter、无 trainable 参数、无 LoRA tensor。G3/G3T
只接受 thinking-off evidence，G4 只接受 thinking-on evidence。注入式
test runtime 必须标记 `test_only`，其 release 不能进入 formal。

### 5.7 FREEZE_RELEASE

冻结并哈希：

- protocol、renderer、Prompt、Schema；
- generator、executor、scorer、statistics 等实际科学源码逐文件 hash；
- 模型及 Processor revision/hash；
- train/dev/final manifests；
- controls donor map、private probes、rule-use subset；
- LoRA target module 清单、配方和三个 seed；
- run order、解码、指标和决策规则。
- stable environment lock 与最大 history compatibility report；
- G0–G4（含 G3T）原始 evidence/重算 attestation；
- 全部 adapter/helper 源码；
- 原 preparation phase root/signature 和 FREEZE 前 receipts binding。

冻结后不得调 Prompt、renderer 或 final。任何实质变化都必须形成新 release signature。

Git commit/dirty 状态应另行记录在 run manifest（若服务器 checkout 可提供），
但不属于 release signature；tests 是进入 release 前的验收证据，也不冒充
科学输入。复现实验所依赖的实际源码由逐文件 SHA-256 直接绑定。

Formal CLI 在 import adapter/factory 以前先重验 release 的全部 source
records、prepared/model locks、当前 checkout 执行源码和 adapter/helper
绝对路径/hash。最终报告也必须沿签名的 preparation binding 回到原准备运行，
不能按目录名猜测或拼接另一轮 receipts。

### 5.8 STAGE_A_FROZEN

从磁盘干净重载 base：

- 不存在 LoRA module；
- 参数全部冻结；
- 无 optimizer；
- 每条请求新上下文；
- 无带答案 demonstration、检索、memory、工具或 self-reflection；
- 对同一 final 六条件依次执行 `frozen_thinking_off` 与
  `frozen_thinking_on`，两臂预测规则都经固定 executor 计算 private probes；
- Qwen rule-use 只在 frozen-off 运行，并作为后续 non-thinking LoRA 的同模式
  诊断基线；本轮不把 rule-use 扩成第二个 thinking 因子；
- thinking-on 先在冻结预算内生成到 `</think>`，随后沿同一自回归前缀进入
  与 off 相同的 tokenizer-exact 四候选 JSON；两种模式均 greedy、无
  sampling、零 retry；
- 保存 raw request、raw response、parse 与运行元数据；
- 零 retry。

两种 frozen mode 的 Stage A receipt 均完成并封存后，才可以执行 G5。

### 5.9 G5

从 train 固定抽取 4 个完整 scenario group，即 16 条样本。每组均包含 C0–C3，而不是从 16 个 group 各挑一条。使用 seed `2026072410` 和正式 LoRA 数值配方 tiny-overfit：

- 最多 200 optimizer steps；
- 每 10 step 评测；
- 第一个达到 parse 16/16、Exact Match 16/16 的 checkpoint 通过；
- 保存、重新加载后仍需 parse 16/16、Exact Match 16/16。

超过 200 steps 仍未通过则停止。不得临时改变配方，G5 结果不能作为能力结果。

### 5.10 STAGE_B_LORA

三个 seed 分别从同一 base revision 初始化，使用 non-thinking train 训练、
non-thinking dev 选 checkpoint：

- 每个 seed `world_size=1`，不使用 DDP；
- 以 scenario group block 为 shuffle 单位，组内顺序固定 C0、C1、C2、C3；
- optimizer 为 `adamw_torch`，betas `(0.9, 0.999)`、epsilon `1e-8`；
- learning-rate scheduler 为 linear；
- 最大 200 steps；
- 每 20 steps dev；
- 主选择指标是 dev Rule Exact Match；
- 并列时依次比较 dev private-probe accuracy、较低 completion loss、较早 step；
- final 绝不参与选择。

GPU 允许以三个独立的单卡 job 并行三个 seed，也允许串行；执行方式不是科学变量。不得把同一 seed 分布到多卡 world size。

G5 与每个正式 seed 返回的训练结果都要由仓库实现完整重算：固定 eval
schedule、group-block data order/digest、optimizer 合同、checkpoint
training state、validation snapshots、序列化结果和 dev selector。自定义
runtime 的“完成”字段本身不构成证据。

### 5.11 FINAL_EVALUATION

每个选定 LoRA checkpoint 在与 frozen thinking-off 完全相同的 final
manifest、条件、Prompt、Schema 和 non-thinking 解码上各运行一次。随后运行：

- 固定 executor 的每 episode 4 个可达、规则敏感 private probes；
- 16 个不同 scenario group 的 rule-use subset；
- group-level paired bootstrap；
- 决策规则和失败诊断。

LoRA 的正式增益只计算 `LoRA non-thinking − frozen thinking-off`。不得与
frozen thinking-on 比，也不得根据 final 选择 frozen 基线。

### 5.12 REPORT

用 `08_RESULTS_TEMPLATE.zh.md` 报告全部结果、全部 seed、parse failure、资源、deviations 和禁止声明。不能只报告最好 seed 或成功子集。

## 6. 随机化和运行顺序

需要随机化的组件使用 protocol 中彼此独立的 seed；表中也保留了尚未消费的
预留槽位：

| 用途 | seed |
|---|---:|
| master | 2026072401 |
| split | 2026072402 |
| opaque IDs | 2026072403 |
| renderer | 2026072404 |
| private probes | 2026072405 |
| controls | 2026072406 |
| run order | 2026072407 |
| G5 | 2026072410 |
| LoRA | 2026072411–2026072413 |
| bootstrap | 2026072420 |

当前 renderer v2 完全确定，不消费随机数；`renderer=2026072404` 是协议中
冻结但未使用的预留 seed，不能据此声称图像做过随机增强或渲染随机化。

`run_order=2026072407` 只用于把 final 的 scenario group block 做一次固定、
可复算的洗牌；同一顺序应复用于各 condition/checkpoint，组内仍保持完整
C0–C3。它不是 condition/checkpoint/GPU 间的拉丁方或完整顺序平衡，不能
声称消除了所有时间或设备效应。若并行执行，应记录每条预测实际使用的设备
和时间用于诊断，但不得据此删样本。

Stage A 中同一 `scenario_group × condition` 的 thinking-off/on 是组内配对
测量，必须使用冻结的平衡顺序（半数组 off→on，半数组 on→off）且相邻执行；
不得先完整跑完一个 mode、观察结果后再决定是否运行另一个 mode。

## 7. 缺失、错误与 retry

- 规则 JSON parse failure：该 episode 的单臂 Rule Exact Match 计 0，并按此
  进入 frozen on-off 配对主指标；
- private probe 对应的规则 parse failure：该 episode 4 个 probe 全记 0；
- rule-use Predicted-rule parse failure：对应 episode accuracy 记 0，分母保持 16；
- thinking reasoning 未闭合、耗尽预算或有限答案无效：原始失败输出和 SHA
  保存到诊断元数据，供评分的 `raw_text` 强制为空，确保该 episode 的单臂
  结果计 0；分母不变，正式请求不得 retry；
- OOM、timeout、CUDA、Processor/张量合同、模型资产或其他基础设施错误：
  保存错误并立即 fail closed，不得把基础设施失败伪装成模型答错；每完成一个
  四 episode arm 就原子写入独立 journal，因此第二个 arm 中断时第一个 arm
  的证据仍在，但 journal 明确不得用于评分或 resume；
- 环境中断：只允许从完整且 signature 匹配的 completed-stage 边界恢复；
- 若且仅若唯一 next-stage snapshot 已提交而 receipt 尚未提交，显式
  `--resume` 可将 orphan state 内容寻址归档并恢复最后 receipt；其他 state
  分歧 fail closed；
- 当前不支持训练 optimizer step 级 resume；未完成训练 attempt 只能在受控
  blocker resolution 后从 step 0 重跑并保留旧 partial artifacts；
- 已完成 stage 不允许覆盖；
- 若 formal prediction 丢失，报告固定分母下的失败和 protocol deviation，不能静默补跑。

## 8. 有效负结果

每个 Frozen mode 的低分只要对应 gates 和 Stage A 运行合同通过，就是可解释的有效负结果；
它不依赖 G5。Frozen–LoRA 比较只有在 G5 通过并完成对应正式合同时才成立。
因此若 G5 失败，必须保留并报告已完成的双-mode Frozen 结果，同时把 LoRA 比较标为
“未建立”，不能把前者一起作废。若 G5 完整执行到 tiny-overfit 审计但判据
失败，参考 adapter 会在该 attempt 下自动写出
`frozen_only_report/results_summary.json` 与 `frozen_only_report/RESULTS.zh.md`；
Stage A 在任何 optimizer 运行前已经计算并保存 frozen-off exact 与因果
负对照判定、on−off 组级 bootstrap、on-vs-最强因果负对照 bootstrap 和
预注册 thinking 判定，partial report 会
原样带入并绑定 Stage A、execution-order 与 G5 文件的路径和 SHA-256。它们是
明确标为 `PARTIAL_G5_BLOCKED` 的 Frozen 有效结果，不是假装完整实验通过。
若 G5 更早因基础设施或实现异常中断，则以已有 receipt 绑定的 Stage A summary
与通用 blocker 为准，同样只允许报告 Frozen，LoRA 仍是“未建立”。
低分可以改变后续资源投入：

- Oracle 高、RGB 低：优先研究视觉读取、时序对齐或未来 JEPA matched comparison；
- train 高、dev/final 低：优先修数据多样性和 group generalization；
- Normal 与负对照接近：不宣称利用了 history；
- executor probes 高而 Qwen rule-use 不受规则影响：把 `rule → model prediction` 独立立项。

低分不能通过事后改 final、筛样本或调阈值“修复”。
