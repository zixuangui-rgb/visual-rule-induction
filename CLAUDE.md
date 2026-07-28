# 服务器 Claude Code 执行合同

## 1. 你的任务

在服务器实际环境中忠实运行
`qwen35-9b-switchdoor-state-perception-factorial-v1`，得到完整原始输出、评分和
报告。你的职责是适配路径、Python/CUDA 环境和启动方式；不是重新设计实验。

不要从父目录、其他分支、旧实验或聊天记录寻找隐藏依赖。本分支仓库根就是完整
交付包。

## 2. 开始前必须做

从仓库根执行：

```bash
python3 scripts/verify_package.py --require-clean
git status --short --branch
git rev-parse HEAD
PYTHONPATH=src python3 -m switchdoor_state_eval --help
PYTHONPATH=src python3 -m switchdoor_state_eval validate-protocol
```

随后完整阅读：

1. `config/protocol.json` 和 `config/protocol.lock.json`
2. `docs/00_SCOPE_AND_DECISIONS.zh.md`
3. `docs/02_DATA_AND_SOLVABILITY.zh.md`
4. `docs/03_MODEL_AND_PROCESSOR.zh.md`
5. `docs/05_SERVER_RUNBOOK.zh.md`

再运行标准库测试：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

这些测试会生成无模型数据并跑完整 mock 流程，时间比普通单元测试长是正常的。

## 3. 服务器现场必须确认

- Python 绝对路径；
- PyTorch、CUDA、driver 与 H800 的兼容性；
- BF16 真实可用；
- Transformers 提供 `Qwen3_5ForConditionalGeneration`；
- `Qwen/Qwen3.5-9B` 的固定 commit 已缓存，或先用独立 `cache-model` 进程下载；
- Processor 与模型来自同一 revision；
- model cache、prepared、runs 路径与磁盘空间；
- 单张 H800 能装下 9B BF16；
- `apply_chat_template(..., enable_thinking=False)` 返回
  `pixel_values`、`image_grid_thw`、`mm_token_type_ids`；
- 448 与 896 的实际视觉网格不同。

把观测到的绝对路径写入 `config/server.local.json`。这个文件被 `.gitignore`
排除，禁止提交密钥或机器私有路径。

## 4. 可调整与不可调整

允许根据服务器调整：

- Python/缓存/prepared/runs 的绝对路径；
- 与现有 CUDA 匹配的 PyTorch 安装方式；
- 兼容的 Transformers 版本或 commit；
- `sdpa`、FlashAttention 或 eager attention backend；
- CUDA 设备编号；
- Slurm、容器或 shell 外层包装；
- 不改变请求的吞吐方式。

每项实际偏差写入 `server.local.json.environment_deviations` 和最终说明。

不得自行调整：

- 模型、revision、BF16、量化、LoRA、thinking；
- 36+36 个场景、6 个布局、12 状态笛卡尔积；
- 8 个 Selection 条件；
- 两个 prompt 或两个 renderer 的语义；
- greedy 解码、96 token 上限、零语义 retry；
- 主指标、排序规则、Top‑2 和 baseline 规则；
- 根据分数增加样本、换 prompt、重跑错题或跳过 Confirmation；
- 引入 JEPA、多帧、crop 或第二个模型。

若服务器兼容性迫使你改变上面任一科学字段，写
`PROPOSED_PROTOCOL_CHANGE.md` 并停止，不要静默改代码后继续。

## 5. 运行顺序

```bash
# 仅安装本地包；Torch/CUDA/Transformers 由服务器按实际环境准备
PYTHON_BIN=/absolute/path/to/python ./scripts/bootstrap_env.sh --execute

# 生成两套数据。目标目录必须尚不存在。
PYTHONPATH=src "$PYTHON_BIN" -m switchdoor_state_eval \
  prepare --output /absolute/path/from/server.local.json

# 独立复核数据。
PYTHONPATH=src "$PYTHON_BIN" -m switchdoor_state_eval \
  audit --prepared /absolute/path/from/server.local.json

# 加载一次模型，完成两次不计分 warmup、Selection、冻结选择、
# Confirmation 和报告。
PYTHONPATH=src "$PYTHON_BIN" -m switchdoor_state_eval \
  run-all --server /absolute/path/to/config/server.local.json
```

也可使用 `scripts/server_entry.sh` 串起相同步骤。

## 6. 网络

如果模型未缓存，先把 `network.allow_download_during_preflight` 设为
`true`，在一个独立进程中只缓存固定 snapshot：

```bash
PYTHONPATH=src "$PYTHON_BIN" -m switchdoor_state_eval \
  cache-model --server /absolute/path/to/config/server.local.json
```

缓存完成后把该字段改回 `false`，再启动 `run-all`。正式进程会在导入
Hugging Face 库之前进入 offline，并只从 commit 名匹配的本地 snapshot
加载。`offline_during_scored_run` 必须保持 `true`；不要在同一进程边下载边
评分。

## 7. 错误与恢复

- JSON 不合法或答案错误：这是模型结果，固定分母计错，不 retry。
- 缺视觉 tensor、模型/revision 不对、CUDA/OOM、文件哈希不对：这是基础设施
  错误，保存日志并停止。
- 中断后可用相同 run 目录再次执行。已完成请求按不可变 raw 文件复核，只补
  缺失 request ID。
- 不得删除低分 raw 文件以触发重跑。
- 如果在一次 model.generate 已完成但 raw 文件尚未落盘时进程崩溃，这个请求
  的调用次数无法从磁盘证明；必须在最终偏差中披露该 crash ambiguity。

## 8. 完成标准

只有同时存在且互相哈希一致时才算完成：

- 288 个 Selection raw；
- Selection 8 条件完整分数与 attestation；
- 72 或 108 个 Confirmation raw；
- Confirmation 分数；
- `summary.json`；
- `report.md`。

“得分低”不影响完成状态；“实验缺失或合同失真”才意味着未完成。
