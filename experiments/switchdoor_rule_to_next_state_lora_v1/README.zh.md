# SwitchDoor rule → next-state LoRA

这是一个独立、轻量的方向 B 实验包。它比较同一 Qwen3.5-9B 在冻结状态和小规模
LoRA 后，能否更可靠地把显式 SwitchDoor DSL 应用于一步 `INTERACT` 状态预测。

先读：

- `EXPERIMENT_PROTOCOL.zh.md`：唯一人类可读科学协议；
- `config/experiment.json`：唯一机器可读事实源；
- `CLAUDE.md`：服务器 Agent 的执行边界。

## 最短流程

核心数据与评分只依赖 Python 标准库：

```bash
PYTHONPATH=src python -m switchdoor_rule_lora prepare --output-dir data/prepared
PYTHONPATH=src python -m switchdoor_rule_lora audit-data --data-dir data/prepared
PYTHONPATH=src python -m unittest discover -s tests -v
```

随后由服务器 Agent 使用 `--help` 查看参考 HF 训练/推理命令，或替换为兼容的服务器
backend，但应保留相同 JSONL 输入输出合同。科学顺序是：

```text
从同一基座、同一 tuning seed 独立训练 epoch 10/20/40 三个 adapter
→ 在 development holdout 上生成并选择 epoch
→ 用 final_train 和三个 seed 从头训练
→ concurrent frozen base 与三个 LoRA 跑同一 confirmation 和 seen 诊断
→ score-confirmation 生成 report.json 和 REPORT.zh.md
```

不得直接从 J4B 的 640 行随机切分；本包已经按模型真正可见的 32 个唯一语义生成
12/4/16 的 train/dev/confirmation 划分。

服务器可以使用任意合理的多卡、sharding、attention 和调度方案。本包不要求单卡，
也不要求特定绝对路径。运行后应保留原始 responses、训练 metadata、checkpoint selection、
`report.json` 和 `REPORT.zh.md`。

LoRA 的精确 target module 名称依赖服务器所安装的模型实现，执行 Agent 应先核对模型结构，
在 runtime 配置中填写 language-backbone prefix 及其下面全部 eligible 线性层的完整名称；
参考代码会拒绝任意删减或把视觉层混入训练。Mock 只用于代码烟雾测试，正式评分命令会拒绝
mock artifact。

当前包的本地测试只验证科学合同和参考代码，不代表真实模型训练已经完成。

## 文件结构

```text
config/experiment.json        科学配置
config/runtime.example.json   环境层示例
prompts/apply_rule.txt         模型 system prompt
src/switchdoor_rule_lora/      数据、训练、推理、评分
tests/test_core.py             核心合同测试
examples/                      人工可读输入输出
```
