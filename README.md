# Dynamic Visual Rule Induction Baseline

这是交给服务器 Claude Code 的 Qwen3.5-9B 实验包。它回答一个明确问题：

```text
有序 RGB 帧 + 动作 → 两字段隐藏规则 JSON
```

比较对象是同一模型、同一视觉接口、同一测试集和同一 thinking-off 解码下的：

```text
裸模型  vs  language-backbone-only LoRA
```

本轮不使用 JEPA，不训练视觉 encoder/connector，不生成开放代码，不加入
next-state 辅助损失，也不设置任何模型分数硬门。

## 文件入口

- `EXPERIMENT_PROTOCOL.zh.md`：科学问题、数据、训练、指标和解释边界；
- `config/experiment.json`：数字、seed、模型 revision 和枚举的唯一事实源；
- `CLAUDE.md`：服务器执行者可调整与不可改变的边界；
- `src/visual_rule_baseline/`：可执行参考实现；
- `tests/`：不调用真实模型的合同测试。

运行时必须使用完整 checkout，因为 `config/` 和 `prompts/` 是科学输入。可用
editable install，或等价设置 `PYTHONPATH=src`：

```bash
python -m pip install -e ".[image,test]"
python -m visual_rule_baseline --help
```

## 已冻结的视觉接口

上一阶段实验负责人报告：`r896__salient__operational` 的 `full exact` 为
88.9%（按一位小数汇报），并且在所比较组合中最高。本包据此在任何动态数据
生成、裸测或训练之前，已经把视觉接口固定为：

```text
resolution = 896
renderer   = salient
prompt     = operational
```

这个决定直接写在 `config/experiment.json`，服务器不得重新搜索或改选视觉
condition。上游原始成绩文件没有包含在本包中，因此 88.9% 被明确记录为实验
负责人提供的结果，而不是本包重新计算的结果，也不表述为统计显著性检验。
这不妨碍本轮严格比较裸模型和 LoRA，因为两者将使用完全相同的固定接口。

运行前先验证冻结配置：

```bash
python -m visual_rule_baseline \
  --config config/experiment.json \
  validate-config --require-resolved-profile
```

## 推荐执行顺序

```text
validate-config --require-resolved-profile
→ build-data
→ audit-data --expect-formal
→ build-controls / build-retention
→ bare-off 与 bare-on 推理
→ 4 个 tuning 训练轨迹，各保存 epoch 1/2/3
→ 12 个 dev snapshot 统一选配方
→ 3 个 final seed 各训练完整 3-epoch 轨迹
→ 加载 dev 选中的 epoch checkpoint
→ 所有 final、controls、rule-use、retention 推理
→ 所有注册预测完成后统一评分
```

`audit-data --expect-formal` 会登记所有 public/scorer/group/train-target manifest
的 SHA-256。训练和正式评分会现场复核这些文件；每个 PNG 还会按内容寻址文件名
重新读取并哈希。完整 prompt bundle 也有配置内的预注册 SHA-256；改动任一
prompt 或任一科学配置字段，都会使协议锁校验失败。controls、rule-use 和
retention 另有派生产物 receipt。

## 两个容易猜错的 CLI 数据合同

`select-recipe --candidates` 接收一个 12 行 JSON 数组。每行描述一个实际完成的
dev snapshot：

```json
[
  {
    "run_id": "r16_lr5e-5_e1",
    "rank": 16,
    "learning_rate": 0.00005,
    "epoch": 1,
    "predictions": "runs/tuning/r16_lr5e-5/e1_dev.jsonl"
  }
]
```

正式文件必须完整覆盖
`rank ∈ {16,32} × lr ∈ {5e-5,1e-4} × epoch ∈ {1,2,3}`；上面只展示一行形状。

`score-primary` 的三个 LoRA 输入使用三个重复的 `SEED=PATH` 参数：

```text
--lora 2026072861=...jsonl
--lora 2026072862=...jsonl
--lora 2026072863=...jsonl
```

所有正式 score 命令还必须传入同一 `--dataset-dir`，以证明 label、预测和训练
来自同一份已审计数据，而不是仅仅“样本数看起来对”。

`build-rule-use` 的 `--main-predictions` 必须是完整
`final_combined_ood` normal-RGB run；若来源是 LoRA，还要传同一份
`--selection-record`。正式 `score-rule-use` 必须再次传同一
`--main-predictions`（LoRA 同样传 selection record）。派生 receipt 会锁住
source rows SHA-256，避免事后换答案后生成 probe、再换回原文件评分。rule-use
推理继续使用来源模型对应的 `bare-off`/`lora-off`、seed 和
`run-id=model-run-id`。

## 服务器适配原则

Claude Code 可以决定实际 CUDA/Transformers/TRL/PEFT 版本、路径、调度器启动
方式、DP/FSDP/DeepSpeed、micro-batch、gradient accumulation、attention
backend 和缓存方式，但必须保持：

- pinned model/revision、BF16、无量化；
- 模型可见输入、prompt、processor/tokenizer/chat-template 语义；
- 数据成员、split 角色、epoch、seed 和全局有效 batch=64；
- language-only LoRA 与 completion-only loss；
- dev-only 选择、final 隔离、固定分母和统计方法。

参考训练器只能在能读出真实 data-parallel 进程数时计算有效 batch；若服务器
采用 TP/PP 混合并行，执行者应改造 runtime audit 去读取真实 DP group，不能把
总进程数冒充 DP 数。不同部署拓扑可以记录为环境差异，不能静默改变科学合同。

本地只需验证参考实现：

```bash
pytest -q
```

真实 Qwen、真实 LoRA 和服务器吞吐不在本地测试中伪装执行。
