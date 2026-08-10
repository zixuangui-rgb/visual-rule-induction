# J6.3：广泛视觉语义 projector 对齐

## 一句话说明

本实验不更换 JEPA、不引入 predictor，也不让模型重新看 RGB。它只回答：

> 在相同的 16-token projector 起点、数据和训练预算下，让 projector 学习更广泛的可见场景、空间关系与动态变化，是否比继续学习三个状态字段，更有利于 LLM 从 JEPA latent 历史中恢复隐藏规则？

## 两条严格配对的路线

两条路线看到完全相同的 latent 帧、动作和问题位置，并从同一个已完成三字段对齐的 projector checkpoint 开始：

- `narrow_continue`：继续生成 `agent_on_switch + red_door + blue_door` 三字段 JSON。
- `broad_alignment`：生成场景描述、原子状态问答、空间关系、相邻帧变化和完整历史摘要。

对齐阶段只训练 projector；JEPA encoder 和 LLM 都冻结。对齐后冻结 projector，两条路线分别接完全相同的 rank-16 LoRA 规则 SFT，输出仍是两字段规则 JSON。最终按同一 root 配对比较规则恢复能力。

## 主数据流

```text
RGB history
  -> frozen V-JEPA encoder
  -> [49,768] observed latent per frame
  -> 16-query projector + time/incoming-action context
  -> frozen LLM during alignment
  -> broad or narrow observable target

aligned projector (frozen)
  -> same full latent history
  -> identical LLM LoRA rule SFT
  -> {switch_mapping, door_response}
```

结构化 gold 状态只用于生成监督答案和离线评分，绝不作为模型输入。主路径不包含 probe、observer JSON、predictor latent 或 RGB。

## 规模

- train：2048 roots × 4 rules × 9 对齐样本 = 73,728 paired examples。
- dev：256 roots × 4 rules × 9 = 9,216 examples。
- confirmation：512 roots × 4 rules × 9 = 18,432 examples；IID、layout-OOD、action-OOD、combined-OOD 各 128 roots。
- 3 个配对训练 seed；统计独立单位始终是 root，不是 QA、帧或 seed。

这些数字由 `config/experiment.json` 唯一管理。

## 服务器 Agent 的最短工作流

```bash
python -m pip install -e '../..'
python -m pip install -e '.[train,test]'

j63-align validate-config --config config/experiment.json
j63-align prepare-data --config config/experiment.json \
  --upstream-data /path/to/j62_data --output /path/to/j63_data
j63-align audit-data --config config/experiment.json --data /path/to/j63_data
```

随后，对每个注册 seed：

1. 用同一个 initial projector 分别运行 `train-alignment --arm narrow_continue` 和 `--arm broad_alignment`。
2. 对两个对齐 checkpoint 分别运行相同的 `train-rule-sft`。
3. 用 `evaluate-rules` 在 dev 做过程记录，但不得据此改变配方。
4. 六个最终 checkpoint 全部冻结后，在 confirmation 各运行一次。
5. 用 `summarize` 进行 root-level 配对汇总，并分别检查四种泛化层。

完整命令参数见 `j63-align <command> --help`。服务器可调整路径、micro-batch、梯度累积、并行方式、缓存和兼容性 API；不得改变两臂可见输入、初始 checkpoint、训练预算、数据划分、输出合同或评分口径。

逐步命令模板见 `RUNBOOK.zh.md`。

## 结果怎样解释

- broad 胜出：支持“更丰富的视觉语言对齐，使 projector 对规则任务更有用”。
- 两者相当：继续三字段对齐已经足够，广泛对齐没有带来实践收益。
- broad 更差：当前广泛目标引入了负迁移或容量竞争，不代表 JEPA latent 没有信息。
- raw latent probe 好、projected probe 差：在同类监督读出器下，projector 后的任务状态更难恢复；这支持“相关信息被丢失或变得难以读取”，但不是互信息损失的直接测量。
- projected probe 好但规则 SFT 低：状态可读，问题更可能在时序聚合或 LLM 规则学习。

任何正结果都只适用于当前 SwitchDoor、observed latent 和固定规则 DSL，不能直接外推到 predictor、规划、ARC-AGI-3 或一般世界模型。

## 不设置能力门

低准确率、类别塌缩或置信区间跨 0 都是合法实验结果，不会停止既定流程。只有泄漏、配对破坏、缺失分母、错误模型身份、非有限计算或基础设施失败才需要修复后补跑同一冻结集合。
