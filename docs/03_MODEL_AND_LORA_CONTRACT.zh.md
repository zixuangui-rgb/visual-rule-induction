# 模型、输入与 LoRA 合同

## 1. 唯一正式 checkpoint

```text
model_id: Qwen/Qwen3.5-9B
revision: c202236235762e1c871ad0ccb60c8ee5ba337b9a
official_task: image-text-to-text
processor: transformers.AutoProcessor
model: transformers.AutoModelForMultimodalLM
precision: bfloat16
quantization: none
trust_remote_code: false
```

不得自动 fallback 到 Qwen3-VL、其他 Qwen3.5、API 模型或更大/更小 checkpoint。服务器不能加载该 revision 时，应报告兼容性 blocker。

模型和 Processor 必须记录实际文件 hash、revision、chat template、图片预处理参数、PyTorch/Transformers/CUDA/PEFT 版本。仅记录模型名不构成可复现锁。

`model-locks` 必须在服务器实际 cache 上产生三份互相配套的文件：

```text
model_asset_manifest.json
processor_interface_lock.json
lora_target_lock.json
```

其中 `model_asset_manifest.json` 枚举冻结 revision 的 snapshot 文件，记录
snapshot 相对路径、普通文件或 symlink 身份、解析后的 cache 内目标、字节数和
SHA-256，并至少证明 config、tokenizer、processor 与 safetensors 资产齐全。
它不记录访问 token。Freeze 前和每次 formal phase 启动时都要从实际 cache
重新计算并比对，不能只相信曾经生成过的 manifest。

`SERVER_PREFLIGHT` 还必须生成稳定的 `environment_lock.json`，绑定依赖版本、
Torch/CUDA/driver、BF16、GPU 型号/显存/计算能力、服务器 runtime 白名单字段
和 formal-offline 策略。节点 UUID、GPU 逻辑编号等不影响计算语义的动态身份
不进入该锁；但包、driver、GPU profile 或 runtime 配置变化会使 formal
模型加载、推理或训练在现场复核时停止，不能静默跨环境继续。

Processor 合同固定为：

- Processor revision 与模型 revision 相同；
- 使用 `apply_chat_template`；
- `add_generation_prompt=true`；
- 图片按 chronology 进入 Processor；
- `preprocessor_config` 与 chat template 均保存并哈希；
- 448×448 renderer frame 在进入 Processor 前不得由数据管线再次 resize；
- 输入或目标发生 truncation 时立即失败；
- padding 使用 `longest`；
- packing 关闭。

`processor_interface_lock.json` 的 schema v2 还必须由服务器上的 live
tokenizer 冻结三类有限输出集合（rule inference、perception、temporal）中
每个 canonical completion 对应的完整 token ID 序列，且序列必须包含 EOS。
每类映射及整个 interface 都做 SHA-256。正式 G3/G3T/G4 gate 不只检查
`raw_text` 属于合法集合，还从这份实际、attestation 绑定的 lock 复核：

```text
raw_text -> lock 中唯一 token IDs（含 EOS）
         == prediction.output_contract.answer_token_ids
```

文本、completion hash 与 token trace 即使被一起改成另一合法答案，只要不与
lock 映射一致，也必须 fail closed。thinking 输出失败时，reasoning 文本和
reasoning token IDs 分别哈希；同长度 token ID 篡改同样必须被拒绝。

Processor 内部按官方配置进行视觉预处理是模型合同的一部分；禁止的是在 Processor 之前由实验代码另行缩放、裁剪或压缩图片。

视觉张量检查必须与请求内容对应：Normal-RGB、perception 等含图片请求必须
产生非空视觉输入，而且 `image_grid_thw` 的首维必须等于请求中的图片数，
证明每一帧都被 Processor 接收；仅有一份非空 `pixel_values` 不能证明九帧
没有被静默丢弃。Oracle-symbolic 等纯文本请求不含图片，不能因为没有视觉
张量而被误判为兼容性失败。两类请求都仍须满足同 revision、模板、非截断和
固定解码合同。

兼容性阶段必须实际跑一次协议允许的最长输入：8 个 action、9 张按时间排序的
448×448 RGB frame，BF16、固定解码、无截断。只用单图 smoke 或较短 history
不能证明正式请求可执行。

## 2. 服务器接口可以适配，语义不能改变

未知服务器可能使用不同的 PyTorch/CUDA 组合和不同 Transformers 版本。Claude Code 可以为当前官方接口做薄适配，例如：

- Auto 类的合法参数名差异；
- multi-image content block 的具体 Python 结构；
- 官方 hard-switch thinking/non-thinking 的等价接口；
- attention backend；
- device placement；
- 本地 cache 与 offline 加载。

适配后的模型必须仍然看到完全相同的图片顺序、动作文本、Prompt 和输出要求。不得为了兼容而：

- 合并或丢弃图片；
- OCR/对象识别后只给文本；
- 加入外部工具结果；
- 改为人工编写 symbolic input；
- 自动修复输出；
- 允许 retry 或多轮反思。

## 3. 输入消息合同

### 3.1 Normal-RGB

每条 episode 使用全新上下文。消息按真实时序交错：

```text
固定 rule_inference_rgb Prompt
[Frame 0]
Action 0: INTERACT
[Frame 1]
Action 1: MOVE_RIGHT
[Frame 2]
...
[Frame T]
```

具体 chat content block 由当前 Processor API 决定，但保存的 canonical request 必须能够复核帧和动作顺序。

模型知道：

- 这是确定性 7×7 Switch-Door；
- 图标和坐标解释；
- 两个隐藏字段；
- 每个字段的两个候选值；
- INTERACT 与 movement 语义；
- 必须返回固定 JSON。

模型不知道：

- 当前规则答案；
- config ID；
- split、group 或 seed；
- symbolic trace；
- private probes；
- donor mapping；
- 其他 episode 的上下文或示例。

### 3.2 Oracle-symbolic

Oracle 使用同一 episode 的无损 world state sequence 与动作。序列化必须程序生成，不得人工概括，且不能直接出现规则字段或答案。它用于建立语言推理与任务合同的上界，不替代 RGB 主条件。

### 3.3 Perception fixture

每个请求只有一张图片，使用 `prompts/perception_calibration.txt` 和对应
Schema。32 张中 16 张是 agent 与红开关共位，16 张与蓝开关共位，四种门
状态在两类中平衡，因此覆盖正式 `INTERACT` 帧的 agent—switch 遮挡。它只
测试对象、位置和门状态读取，不产生规则分数。

### 3.4 Rule-use probe

给定显式规则、一个未见 symbolic state 和一个 action，要求输出 next-state JSON。四个 condition 只改变规则信息：

- Oracle-rule；
- Predicted-rule；
- Wrong-one-field-rule；
- No-rule。

这一请求使用全新上下文，不能携带之前规则推断对话。

## 4. 输出和严格解析

规则输出只能是一个 JSON object，且恰好包含：

```json
{
  "switch_mapping": "same_color",
  "door_response": "toggle"
}
```

Parser 接受 JSON 合法的空白与字段顺序差异，但拒绝：

- markdown code fence；
- 前后解释文本；
- 多个 JSON object；
- 缺字段；
- 多字段；
- Schema 外取值；
- 宽松同义词；
- 截断或非 JSON。

解析失败在固定分母中计错，不进行 regex 抢救、模型自修复或人工修复。保存 raw response，以便区分格式失败和语义失败。

## 5. 固定解码与 Thinking 配对

```text
frozen modes: thinking_off, thinking_on
do_sample: false
num_beams: 1
retry_count: 0
batch_size: 1
fresh_context_per_episode: true
```

Thinking-off 使用 `enable_thinking=false`，从首个生成 token 起直接进入
tokenizer-exact 四候选 JSON 解码。

Thinking-on 使用 `enable_thinking=true`，并严格分成同一自回归序列的两段：

1. 在协议冻结的 reasoning budget 内自由生成，必须出现闭合 `</think>`；
2. 保留原 prompt 与全部已生成 reasoning token，沿同一前缀继续生成，答案段
   只允许与 off 完全相同的四个合法 JSON。

不得从第一个 token 就对 thinking-on 使用四候选 trie，否则会阻断 reasoning；
不得把 reasoning 文本丢弃后重新问第二次，也不得把它改写、总结或作为新 user
message。第二段手工续接时，Qwen3.5 Processor 返回的 `mm_token_type_ids`
必须与新增 reasoning/分隔符同步扩展；新增 token 都是文本类型 0，dtype/device
保持不变，未知的 prompt-aligned 张量继续 fail closed。

未闭合、耗尽预算或有限答案无效按固定分母记错并保存 raw trace，零 retry。
CUDA/OOM、Processor/张量合同和模型资产等基础设施错误必须中止，不能记成模型
答案错误。

两种模式都使用 greedy，目的只是隔离官方 hard switch 的影响。Qwen 官方模型
页推荐 sampling；因此本实验不得宣称测得 Qwen3.5-9B 的最佳可能性能，只能
声明固定 greedy decoder 下的 hard-switch 配对结果。

## 6. Stage A 冻结证明

在任何正式 frozen 请求以前，生成机器可读审计：

```text
total_parameter_count
trainable_parameter_count == 0
adapter_or_lora_module_count == 0
model_id/revision/hash
dtype summary
quantization == none
vision module summary
```

兼容性阶段可以在独立子解释器里注入 adapter 来检查 PEFT 接口，但不能执行
optimizer step。必须保存 child PID、return code 和参数审计，等待子进程完全
退出后才算 smoke 完成。Stage A 随后必须在正式进程中从磁盘重新加载 base，
重新执行上述审计；不能复用注入过 adapter 的 Python 对象或进程。

Stage A 两种 frozen mode 都不允许：

- SFT/LoRA；
- demonstration；
- retrieval；
- memory；
- tool/executor 辅助；
- 多轮 self-reflection；
- 跨 episode 对话；
- 根据输出重试。

G3/G3T/G4 虽然发生在 release freeze 以前，也必须使用同一精确 revision 的干净
Hugging Face base：G3/G3T 固定 thinking-off，G4 固定 thinking-on；
`backend=huggingface`、`formal_model=true`、无 adapter
路径、trainable parameter 为 0、adapter/LoRA tensor 为 0。测试 runtime
只能用于无模型合同测试，必须显式标记 `test_only`；由它产生的 release 带
测试 marker，formal CLI 会拒绝使用。

## 7. LoRA target discovery

Qwen3.5 的实际语言模块命名可能随 Transformers 版本和 checkpoint 架构变化，因此协议不硬写一份未经服务器验证的 module name。正式策略是：

1. 从实际 checkpoint 枚举所有 `torch.nn.Linear`；
2. 只保留名称提示属于语言侧的模块，如 `language_model`、`text_model`、`model.layers` 或 `.layers.`；
3. 排除名称包含 `visual`、`vision`、`connector`、`projector`、`embed`、`embedding`、`lm_head`、`output`；
4. 人工/程序核对模块父路径确属语言主干；
5. 在 Stage A final 前锁定精确完整名称列表及其 hash；
6. Stage B 三个 seed 使用完全相同列表。

发现列表为空、包含视觉模块或不同 seed 列表不一致时必须停止。不能在看过 final 后扩大 target。

## 8. 冻结范围

Stage B 中以下参数必须保持冻结：

- 原生 vision encoder；
- vision connector/projector；
- token embedding；
- output/lm head；
- 所有未在锁定 target 清单中的参数。

只有语言主干锁定线性模块内的 LoRA adapter 可训练。训练前必须生成机器可读的
trainable contract，逐 tensor 保存 name、shape、dtype、numel，并保存总参数量、
可训练参数量、可训练占比、dtype 分布和 names hash；该合同随
`training_result.json` 和 stage receipt 被绑定。任何 FP32/FP16 或混合 dtype 的
可训练 LoRA tensor 都必须 fail closed。

## 9. 训练样本和 loss

训练输入与 frozen thinking-off 的 Normal-RGB 完全相同，chat template 明确
使用 `enable_thinking=false`，assistant target 是 ground-truth 两字段 JSON。
Loss 只计算 assistant 目标 JSON token：

- 图片和视觉 token 不计语言 loss；
- system/user Prompt 不计 loss；
- padding 不计 loss；
- 不训练 chain-of-thought；
- 不训练、蒸馏、伪造或缓存 thinking trace；
- 不加入 rule-use、next-state 或 private probe 样本；
- 不混入 JEPA latent。

必须用单元测试或一个可查看的 token-mask fixture 证明：

```text
target JSON token mask = 1
其他 token mask = 0 / ignore_index
```

仅能从 train 读取训练 target，dev 仅用于 checkpoint 选择，final target 不能进入 trainer 进程。

## 10. LoRA 数值配方

```text
precision: bf16
rank: 16
alpha: 32
dropout: 0.05
learning_rate: 1e-4
weight_decay: 0.0
optimizer: adamw_torch
optimizer_betas: (0.9, 0.999)
optimizer_epsilon: 1e-8
lr_scheduler: linear
effective_batch_size: 16
world_size_per_seed: 1
shuffle_unit: scenario_group_block
within_group_rule_order: C0,C1,C2,C3
max_training_steps: 200
warmup_ratio: 0.05
gradient_clipping: 1.0
eval_interval_steps: 20
```

这里的 `precision: bf16` 同时约束 base model/forward 与 LoRA adapter 权重，
不是“仅 base 为 BF16、adapter 默认为 FP32”。PEFT 创建与重载 adapter 时都
必须显式使用 `autocast_adapter_dtype=False`；不能依赖其默认值，因为默认自动
转换会把 FP16/BF16 adapter 提升为 FP32。训练前的 trainable contract 和正式
adapter 重载都必须现场验证 LoRA tensor 仅为 `torch.bfloat16`。

服务器启用 gradient checkpointing 时，训练实现必须同时调用
`gradient_checkpointing_enable()` 与 `enable_input_require_grads()`，避免
冻结 embedding 使 LoRA 反向图断开；任一 API 缺失立即阻塞。每个 optimizer
step 在裁剪前、`optimizer.step()` 前后都逐项检查全部可训练 LoRA gradient
存在且 finite，缺失、NaN 或 Inf 均不得继续 scheduler 或清梯度。

服务器显存只允许改变 micro batch 与 accumulation 的拆分，乘积必须等于 16。不能通过增加 GPU 数改变 effective batch 或优化步数。

训练数据先在 scenario group block 层用固定 seed 洗牌，每个 block 内依次为 C0、C1、C2、C3。这样保留配对结构并避免把相邻样本顺序与标签混淆。每个 seed 的 world size 固定为 1；三个 seed 可以并行成三个独立单卡 job，但同一 seed 不做 DDP。

## 11. G5 tiny-overfit

G5 不是超参数搜索，而是管线自检：

```text
examples: 4 个完整 scenario group，共 16 条，每组 C0–C3
seed: 2026072410
max steps: 200
eval every: 10
```

必须达到：

- 内存中 adapter parse 16/16；
- 内存中 Rule Exact Match 16/16；
- 保存重载后 parse 16/16；
- 保存重载后 Rule Exact Match 16/16。

第一个满足条件的 checkpoint 即通过。失败时检查 target、mask、数据配对和保存加载；不能追加步数或调学习率。

## 12. 三个正式 LoRA seed

```text
2026072411
2026072412
2026072413
```

每个 seed：

1. 从相同 base revision 独立加载；
2. 注入相同 target 清单；
3. 使用相同 non-thinking train/dev；
4. 使用相同配方；
5. 独立保存 checkpoints 和日志；
6. 用 dev 选择一个 checkpoint；
7. 在 final 上一次性运行。

每个 checkpoint 的 dev 选择和 final 六条件推理都必须
`enable_thinking=false`。LoRA 只与 frozen thinking-off 配对计算增益；不得
与 frozen thinking-on 比较为训练收益，也不得看 final 后选择基线。若未来要
训练 thinking-mode LoRA，必须另建协议并定义合法 reasoning supervision。

三个 seed 可以作为三个 `world_size=1` 的独立 job 并行放在不同 GPU，也可以串行。不能让某个 seed 因设备差异使用不同 dtype、batch 或代码。

当前 formal v3 必须完成三个 seed。若资源只允许一个 seed，只能在 formal
开始以前另开并预先声明一个独立的 engineering/exploratory phase，使用不同
run root/signature，不能在当前 frozen formal release 内删减。另外开的单
seed 结果不能满足“三 seed 稳定增益”判据，也不能写成 formal LoRA 结论。
若 formal v3 已开始后才出现资源中断，应保留为 `PARTIAL/INVALID`，不能事后
把同一 run 改名为 pilot。

## 13. Checkpoint 选择

Checkpoint 选择主指标（只用于 dev 选点，不是 final 科学主指标）：

```text
dev_rule_exact_match
```

并列依次比较：

1. `dev_private_probe_accuracy`；
2. 更低的 `dev_completion_loss`；
3. 更早的 step。

选择逻辑应由程序一次完成并保存候选表。三个正式 seed 的训练结果必须由
`select-checkpoints` 合并为一个 `selected_checkpoints_manifest.json`；
manifest 逐项绑定 training result hash、best step、adapter tree hash 和
LoRA target lock。Final 指标不能被选择函数读取，LoRA final runner 也不得
加载该 manifest 以外的 adapter。

不能只相信 runtime 返回的 `training_result.json`。G5 和每个正式 seed 在
进入 selector/final 前，都必须由仓库代码现场重算并逐项比对：

- 固定 seed、完整 optimizer step 数和全部 eval step；
- G5 的 4 个完整 group/16 条，或 Stage B 的 64 个完整 group/256 条训练输入；
- group-block 数据顺序、`data_order.json` 与 digest；
- optimizer、warmup、batch/accumulation、world-size 和 gradient-checkpointing 合同；
- 每个 checkpoint 的 `training_state.json` 与全部 validation snapshot；
- stage receipt 对所有 checkpoint 目录做整树绑定；selector 另对最终选中
  checkpoint 的 adapter tree 独立重哈希；
- dev-only tie-breaker 选出的 best step；
- 内存结果与序列化 `training_result.json` 完全一致。

任一项不一致都属于 implementation/validity failure，不得让自定义 runtime
自行声明“训练完成”后跳过。

这里的“全量重算”不等于再次生成或逐 checkpoint 重新评分 raw prediction：
validation callback 产生的原始预测和 snapshot 由冻结源码生成，并由 stage
目录/receipt hash 保护；validator 重算的是步表、训练合同和 selector。若将来
需要抵抗恶意 runtime，应在新实现中再绑定每步 prediction digest 并独立重评分，
不能把当前审计链描述成密码学远程证明。

## 14. 保存与重载

每个 adapter artifact 至少包含：

- base model ID、revision 与 hash；
- PEFT config；
- 精确 target module 列表；
- adapter weights hash；
- seed 和训练 step；
- optimizer/scheduler 状态是否保存；
- trainable parameter audit；
- selected-by-dev 证据；
- reload smoke 结果。

重载时必须验证 base、protocol 和 target hash。不能把 adapter 加载到另一 revision 后继续称为同一实验。

## 15. 资源适配边界

可以：

- 三个独立、world_size=1 的 seed job 用 3 卡并行或 1 卡串行；
- 独立使用一张评测卡；
- 调整 workers；
- 使用兼容 attention backend；
- 通过 accumulation 保持 effective batch 16。

不可以：

- OOM 后自动量化；
- 缩短 history 或图片；
- 降低 final 样本数；
- 只评最好 seed；
- 减少 controls；
- 改为训练视觉模块；
- 超过 200 steps；
- 按 final 选择 checkpoint。

当前 formal v3 的 12 个 stage、双 frozen 六条件、三个 non-thinking seed
六条件，以及 frozen-off 加三个 LoRA seed 的 rule-use 都是冻结
合同，不能因为 1–2 天不足而在同一 release 中延期、删减或改分母。若只想先做
单 seed 或不含 rule-use 的工程摸底，必须在 formal 前另开、预先声明为
exploratory/engineering phase；它不能套用本 v3 的正式稳定性判据或结论。
