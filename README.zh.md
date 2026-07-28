# Qwen3.5-9B 单帧 Switch-Door 状态感知实验

这是一个独立、轻量、可审计的服务器实验包。它不训练模型，只测试：

> 固定 Qwen3.5-9B、关闭 thinking、每次只看一张图时，哪一种“图片分辨率 × 门的画法 × prompt”最容易让模型正确读出当前状态？

模型必须输出三个字段：

```json
{
  "agent_on_switch": "red | blue | none",
  "red_door": "open | closed",
  "blue_door": "open | closed"
}
```

## 实验规模

- Selection：3 个布局 × 每布局 12 个完整状态 × 8 个条件 = 288 次。
- Confirmation：3 个全新布局 × 2 或 3 个不重复条件 × 12 个状态 = 72 或 108 次。
- 总计：360–396 次计分调用。
- 正式计分前另做 2 次明确标记为不计分的端到端 warmup generation（同一场景
  的 448/896 输入），用于验证真实视觉生成链路、显存与分辨率操作。

8 个条件是完整 `2×2×2`：

- 分辨率：448 / 896（均从符号状态原生重绘）；
- renderer：legacy / salient；
- prompt：legacy / operational。

baseline 固定为 `r448__legacy__legacy`。Selection 按预注册顺序选 Top‑2；
Confirmation 跑 Top‑2，并在其不含 baseline 时额外加入 baseline。因此 baseline
不会重复调用。

## 本轮明确不做

本轮没有 LoRA、训练、JEPA、DINO、视频、多帧 history、动态变化、隐藏规则、
代码生成、裁剪图、文字标注或其他模型。它是后续动态规则推断之前的静态视觉
输入校准，不是最终项目。

## 最短使用顺序

服务器 Claude Code 先阅读：

1. `CLAUDE.md`
2. `config/protocol.json`
3. `docs/00_SCOPE_AND_DECISIONS.zh.md`
4. `docs/05_SERVER_RUNBOOK.zh.md`

然后在仓库根目录：

```bash
python3 scripts/verify_package.py --require-clean
PYTHONPATH=src python3 -m switchdoor_state_eval validate-protocol
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

复制并填写服务器配置：

```bash
cp config/server.example.json config/server.local.json
```

根据服务器的 CUDA/Torch 实际情况准备 Python 环境。不要让本包自动安装一个
可能与服务器 CUDA 不匹配的 Torch wheel。随后：

`model_cache_dir`、`prepared_root`、`runs_root` 必须使用仓库外三个互不包含
的绝对路径。

```bash
PYTHONPATH=src /absolute/path/to/python -m switchdoor_state_eval \
  prepare --output /absolute/path/to/prepared

PYTHONPATH=src /absolute/path/to/python -m switchdoor_state_eval \
  audit --prepared /absolute/path/to/prepared

PYTHONPATH=src /absolute/path/to/python -m switchdoor_state_eval \
  run-all --server /absolute/path/to/config/server.local.json
```

也可以在完成配置后使用包装脚本：

```bash
PYTHON_BIN=/absolute/path/to/python \
  ./scripts/server_entry.sh /absolute/path/to/config/server.local.json
```

## 关于“门控”

本实验没有任何准确率、解析率或模型分数门槛。即使 8 个条件全部表现很差，
也必须完成预注册的 Selection、选择记录、Confirmation 和报告。

以下错误仍会停止，因为继续运行将不再是同一个有效实验：

- 模型 ID/revision、BF16、thinking-off 或无 LoRA 合同不成立；
- 图片、prompt、schedule 或哈希被修改；
- 数据不是完整 12 状态、存在遮挡/标签泄漏或像素 oracle 读不回答案；
- 448 与 896 被 Processor 压成相同视觉网格；
- 模型调用缺失、CUDA/OOM、Processor 没有传入视觉 tensor。

这些是实验有效性检查，不是“分数不够好就不让跑”的硬门。

## 输出

运行目录中至少包含：

```text
preflight.json
selection/
  raw/*.json
  predictions.jsonl
  scores.json
  attestation.json
confirmation/
  schedule.jsonl
  raw/*.json
  predictions.jsonl
  scores.json
summary.json
report.md
```

每个 raw 文件只写一次。恢复时只补尚未出现的 request ID，已经记录的输出不会
因为分数低而重跑或覆盖。
