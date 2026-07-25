# 完整实验协议

## 1. 研究问题与最小因果比较

本实验回答两个主问题：

**RQ1，冻结裸测：** 完全不训练的 Qwen3.5-2B 能否根据按动作对齐的 RGB history，在四个已知候选中选出唯一隐藏规则？

**RQ2，LoRA 增益：** 当视觉 encoder、视觉连接路径、embedding 和 output head 都冻结时，语言主干 LoRA 能否提高同一 final holdout 上的规则 Exact Match？

唯一主要干预变量是：

```text
同一 checkpoint、同一视觉输入、同一 Prompt、同一数据、同一评分器

完全冻结
versus
仅语言主干 LoRA
```

因此 LoRA 成功表示“冻结视觉路径中已有信号可以被语言侧轻量适配更好利用”，不表示视觉 encoder 被训练或改进。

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

- `frozen`；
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

按 protocol seeds 生成 116 个 scenario group、464 条 episode 与 32 张 perception fixture，写入内容寻址的 prepared release。生成器还要冻结：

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

### 5.6 G3–G4

**G3 单帧视觉校准**

使用 32 张独立 fixture。它们不是容易的“agent 在空白地板”图：16 张把
agent 放在红开关上，16 张放在蓝开关上，并在两种 agent—switch 共位条件下
平衡四种门状态。这直接覆盖正式 `INTERACT` 帧的遮挡/图层构念。七个评分
字段分别是 agent 位置、红开关位置、蓝开关位置、红门位置、红门状态、蓝门
位置、蓝门状态；每个字段都必须至少 `29/32` 正确。若失败，只允许在
calibration 阶段调整 renderer 或等价输入接口；改动后所有受影响数据和
gates 必须重建。

**G4 Oracle-symbolic**

给同一 Qwen 无损符号 history 和动作，但不提供规则答案。要求 calibration `≥15/16`，dev `≥58/64`。失败说明任务说明、序列化、解析或语言推理链路尚不可靠，不能把 RGB 失败归因于视觉。

G0–G4 attestation 必须由 reference adapter 或 `build-gate-attestation` 从
prepared tree 与原始 G3/G4 prediction evidence 生成，不允许人工填写 PASS、
计数或分母。Freeze 时还会独立重算一次。

G3/G4 prediction evidence 必须来自精确 model ID/revision 的 Hugging Face
clean base，并证明无 adapter、无 trainable 参数、无 LoRA tensor。注入式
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
- G0–G4 原始 evidence/重算 attestation；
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
- 按固定顺序执行 frozen final Normal 和预注册 controls；
- 保存 raw request、raw response、parse 与运行元数据；
- 零 retry。

完成并封存 Stage A receipt 后，才可以执行 G5。

### 5.9 G5

从 train 固定抽取 4 个完整 scenario group，即 16 条样本。每组均包含 C0–C3，而不是从 16 个 group 各挑一条。使用 seed `2026072410` 和正式 LoRA 数值配方 tiny-overfit：

- 最多 200 optimizer steps；
- 每 10 step 评测；
- 第一个达到 parse 16/16、Exact Match 16/16 的 checkpoint 通过；
- 保存、重新加载后仍需 parse 16/16、Exact Match 16/16。

超过 200 steps 仍未通过则停止。不得临时改变配方，G5 结果不能作为能力结果。

### 5.10 STAGE_B_LORA

三个 seed 分别从同一 base revision 初始化，使用 train 训练、dev 选 checkpoint：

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

每个选定 LoRA checkpoint 在与 frozen 完全相同的 final manifest、条件、Prompt、Schema 和解码上各运行一次。随后运行：

- 固定 executor 的每 episode 20 个 private probes；
- 16 个不同 scenario group 的 rule-use subset；
- group-level paired bootstrap；
- 决策规则和失败诊断。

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

当前 renderer v1 完全确定，不消费随机数；`renderer=2026072404` 是协议中
冻结但未使用的预留 seed，不能据此声称图像做过随机增强或渲染随机化。

`run_order=2026072407` 只用于把 final 的 scenario group block 做一次固定、
可复算的洗牌；同一顺序应复用于各 condition/checkpoint，组内仍保持完整
C0–C3。它不是 condition/checkpoint/GPU 间的拉丁方或完整顺序平衡，不能
声称消除了所有时间或设备效应。若并行执行，应记录每条预测实际使用的设备
和时间用于诊断，但不得据此删样本。

## 7. 缺失、错误与 retry

- JSON parse failure：主指标计 0；
- private probe 对应的规则 parse failure：该 episode 20 个 probe 全记 0；
- rule-use Predicted-rule parse failure：对应 episode accuracy 记 0，分母保持 16；
- OOM、timeout 或 backend error：保存错误；正式请求不得自动 retry；
- 环境中断：只允许从完整且 signature 匹配的 completed-stage 边界恢复；
- 若且仅若唯一 next-stage snapshot 已提交而 receipt 尚未提交，显式
  `--resume` 可将 orphan state 内容寻址归档并恢复最后 receipt；其他 state
  分歧 fail closed；
- 当前不支持训练 optimizer step 级 resume；未完成训练 attempt 只能在受控
  blocker resolution 后从 step 0 重跑并保留旧 partial artifacts；
- 已完成 stage 不允许覆盖；
- 若 formal prediction 丢失，报告固定分母下的失败和 protocol deviation，不能静默补跑。

## 8. 有效负结果

Frozen 低分只要 G0–G4 和 Stage A 运行合同通过，就是可解释的有效负结果；
它不依赖 G5。Frozen–LoRA 比较只有在 G5 通过并完成对应正式合同时才成立。
因此若 G5 失败，必须保留并报告已完成的 Frozen 结果，同时把 LoRA 比较标为
“未建立”，不能把前者一起作废。低分可以改变后续资源投入：

- Oracle 高、RGB 低：优先研究视觉读取、时序对齐或未来 JEPA matched comparison；
- train 高、dev/final 低：优先修数据多样性和 group generalization；
- Normal 与负对照接近：不宣称利用了 history；
- executor probes 高而 Qwen rule-use 不受规则影响：把 `rule → model prediction` 独立立项。

低分不能通过事后改 final、筛样本或调阈值“修复”。
