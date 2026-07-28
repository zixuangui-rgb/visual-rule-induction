# 服务器运行手册

## 1. 验收 checkout

```bash
python3 scripts/verify_package.py --require-clean
git status --short --branch
git rev-parse HEAD
find . -maxdepth 3 -type f | sort
```

必须看到 `PACKAGE_VERIFICATION_PASS`。如果失败，保存日志并停止；不要删除
校验、改哈希或从旧分支复制文件来“修到通过”。

## 2. 环境准备

先观测：

```bash
nvidia-smi
/absolute/python -V
/absolute/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_bf16_supported())'
/absolute/python -c 'import transformers; print(transformers.__version__)'
```

本项目的 `pyproject.toml` 不自动安装 Torch。服务器需要选择与本机 CUDA/driver
匹配的现有环境。可用：

```bash
PYTHON_BIN=/absolute/python ./scripts/bootstrap_env.sh --execute
```

它只把当前仓库 editable 安装进指定解释器，不负责猜 CUDA wheel。

## 3. 配置

```bash
cp config/server.example.json config/server.local.json
```

填写：

- `python_executable`
- `repository_root`
- `model_cache_dir`
- `prepared_root`
- `runs_root`
- CUDA device、attention implementation 和实际 GPU 名称约束

`repository_root` 必须是当前分支仓库根。model cache、prepared 与 runs
都必须放在仓库外，彼此也不能互相包含；这样不会污染 clean checkout 或交付
manifest。

## 4. 生成与审计数据

prepared 目录必须尚不存在：

```bash
PYTHONPATH=src "$PYTHON_BIN" -m switchdoor_state_eval \
  prepare --output /absolute/prepared/path
```

随后独立重审：

```bash
PYTHONPATH=src "$PYTHON_BIN" -m switchdoor_state_eval \
  audit --prepared /absolute/prepared/path
```

不要在失败后手改 manifest。修复代码意味着新 commit、新数据目录和新审计。

## 5. 模型缓存

若权重已完整缓存：

```json
"allow_download_during_preflight": false
```

若未缓存，先把该字段设为 true，并单独执行：

```bash
PYTHONPATH=src "$PYTHON_BIN" -m switchdoor_state_eval \
  cache-model --server /absolute/path/config/server.local.json
```

缓存完成后必须改回 false，再启动正式 `run-all`。正式进程在导入 Hugging Face
库之前设置 offline，只从 commit 名匹配的本地 snapshot 读取。这样下载和评分
不会发生在同一个进程。不要改成 `revision: main`。

## 6. 正式执行

```bash
PYTHONPATH=src "$PYTHON_BIN" -m switchdoor_state_eval \
  run-all --server /absolute/path/config/server.local.json
```

流程固定为：

```text
prepared audit
→ load one frozen model
→ generate two unscored warmups on the same scene at 448/896
→ 288 Selection calls
→ score all 8
→ freeze Top-2 attestation
→ build 72/108 Confirmation schedule
→ Confirmation calls
→ score and report
```

运行中不要让 Claude Code根据中间输出改 prompt、renderer 或样本。

## 7. 时间与资源预期

在一张 H800 上：

- 数据生成与完整像素审计：约 1–5 分钟；
- 模型加载/首次编译：约 5–30 分钟，缓存与环境影响很大；
- 360–396 个单图短输出：常见约 15–90 分钟；
- 评分与报告：约 1–5 分钟。

正常规划 1–2 小时；首次服务器兼容适配预留 2–4 小时。模型下载时间不计入。
参考执行器固定单进程单卡，并用 run-root 独占锁拒绝共享目录并发，不强制 4 卡
tensor parallel。多卡 sharding 不属于本交付包，不能现场临时开启。

## 8. 中断恢复

重复执行相同 `run-all`：

- 已有 raw 文件先校验身份和哈希；
- 只补缺失 request ID；
- 已有 predictions/scores/attestation 必须逐字等价；
- 低分输出不能删除或覆盖。

基础设施错误应记录：

- 命令与 commit；
- server.local（去除敏感信息）hash；
- Python/Torch/Transformers/CUDA；
- 已完成 request 数；
- 最后一个错误和 stack trace；
- 是否存在 model.generate 完成但未落盘的 crash ambiguity。
