# SwitchDoor J6.1：长历史、状态保持的 direct JEPA latent 接口

本实验回到 J6 主线，只回答一个问题：冻结 V-JEPA 的真实观测 latent 经过更宽、带时间与动作信息、并被直接约束保留状态的 bridge 后，能否让 LLM 在未见 root 上恢复 SwitchDoor 的两字段隐藏规则？

模型主路径为：

```text
8–11 张真实环境帧
→ 冻结 V-JEPA encoder
→ 每帧 [49,768] observed latent
→ 16-query bridge + 帧时间编码 + incoming-action 编码
→ LLM soft tokens
→ {switch_mapping, door_response}
```

LLM 不接收 RGB、observer/probe 文本、结构化状态、规则 ID 或 predictor 输出。动作同时以普通文本保留；learned incoming-action embedding 只是给视觉 soft tokens 增加明确的转移上下文。

## 从哪里开始

1. [实验协议](EXPERIMENT_PROTOCOL.zh.md)解释问题、对照、训练和结论边界。
2. [科学配置](config/experiment.json)是数字、条件和决策规则的唯一机器可读事实源。
3. [服务器交接](CLAUDE.md)区分不可改变的科学项与可适配的工程项。
4. `src/j61_long_history/` 提供数据、bridge、训练、评分和报告的参考实现。
5. `tests/` 只检查会影响科学解释的核心合同。

## 最短执行顺序

从本 J6.1 目录安装共享环境和本包；服务器可使用等价的虚拟环境或依赖管理器：

```bash
python -m pip install -e '../..[image]'
python -m pip install -e '.[server]'
```

这里的 `../..` 指向同仓库的 `qwen35_9b_dynamic_rule_lora_baseline_v1` 根包，其中包含正式 `visual_rule_baseline` 环境。不要把它改成指向 `experiments/` 的错误层级。

先运行三个不涉及真实 9B 训练的检查：

```bash
switchdoor-j61 validate-config --config config/experiment.json
python -m pytest -q
switchdoor-j61 prepare-data --config config/experiment.json --output-dir work/smoke --smoke-roots-per-partition 1
switchdoor-j61 audit-data --config config/experiment.json --data-dir work/smoke --smoke
```

服务器 Agent 应先根据 `config/runtime.example.json` 填写真实路径并核验少量样例，再按以下逻辑执行：

```text
准备长历史和 observed latent cache
→ audit data / latent / history
→ A1：训练 bridge + 七字段 state head
→ 冻结 state head
→ A2：冻结 LLM 的 state-to-language 对齐
→ B：规则 SFT，同时经固定 state head 约束状态保持
→ dev 上选择 FULL 的 projector-only 或 rank-16 LoRA 及 epoch
→ 冻结选择
→ 三个 final seed 完成后一次性评估 confirmation
```

开发阶段同时运行预注册的小型消融，但它们不能参与正式 recipe 选择。没有能力分数硬门；低分、恒猜或某个消融反常都是要完整报告的结果。

`extract-features` 需要服务器提供一个 `module:factory` 薄适配层。factory 接收 `config` 与 `runtime`，返回带完整 feature-contract `metadata` 且实现 `encode(image_paths) -> [B,49,768]` 的冻结 encoder；真实 V-JEPA API、设备与 batching 不在本包写死。完整 checkpoint 依赖图和 confirmation 解盲顺序见 `CLAUDE.md`。

## 工程边界

参考实现不会假装知道服务器的 CUDA、GPU 拓扑、缓存目录或分布式框架。服务器 Agent 可以适配这些内容，只要保持数据划分、模型实际输入、训练范围、有效 batch、比较条件、评分分母和 confirmation 隔离不变，并记录实际实现。
