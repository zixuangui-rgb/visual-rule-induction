# Stage 4B：稳定规则条件 Action-JEPA 选型

本包只回答一个问题：冻结 Stage 4 环境、V-JEPA encoder 和一步 latent-successor
接口后，哪一个事前登记的 predictor 训练/条件注入方案与 scalar latent readout，能够在
新初始化、新数据顺序和 fresh L3 topology roots 上稳定形成可用于首动作规划的规则信息。

科学协议见 `EXPERIMENT_PROTOCOL.zh.md`；所有数字与枚举的唯一机器事实源是
`config/experiment.json`。本包不训练 V-JEPA、不接入 LLM、不做 RL 或递归 latent
rollout。

## 1. 初始化与无学习预检

```bash
uv sync --extra test
cp config/runtime.example.json config/runtime.server.json
# 编辑 runtime.server.json 中的服务器路径、device 与 encoder batch。

switchdoor-stage4b audit-design
switchdoor-stage4b compute-training-scales \
  --runtime config/runtime.server.json \
  --output /artifacts/stage4b/audits/training_scales.json

switchdoor-stage4b emit-jobs \
  --phase development \
  --output /artifacts/stage4b/manifests/development.json
```

`audit-design` 只在内存中重建事前固定的 procedural registry，并只输出 aggregate exact-H1
检查；它不持久化 root identity，也不把 fresh 数据交给选择器。正式 fresh JSONL/RGB
只能在 selection lock 之后生成。

## 2. 原子训练与开发评估

调度器对 manifest 中每个 `job_id` 调一次：

```bash
switchdoor-stage4b train-job \
  --manifest /artifacts/stage4b/manifests/development.json \
  --job-id '<job_id>' \
  --runtime config/runtime.server.json \
  --artifact-root /artifacts/stage4b \
  --training-scales /artifacts/stage4b/audits/training_scales.json
```

每个 development job 的 epoch 20/40 raw checkpoint 都必须评估；输出文件名必须唯一：

```bash
switchdoor-stage4b evaluate-development \
  --checkpoint '/artifacts/stage4b/checkpoints/<job_id>/epoch_20_raw.pt' \
  --runtime config/runtime.server.json \
  --output '/artifacts/stage4b/metrics/development/<job_id>__e20__raw.json'
```

初筛完整 roster 恰为 300 份 metrics：predictor 240、readout 36、direct-policy 24。
用 Bash 数组把每个路径各展开成一次 `--metric`：

```bash
DEV_METRIC_ARGS=()
while IFS= read -r metric; do
  DEV_METRIC_ARGS+=(--metric "$metric")
done < <(find /artifacts/stage4b/metrics/development -type f -name '*.json' | sort)

switchdoor-stage4b select-initial \
  "${DEV_METRIC_ARGS[@]}" \
  --output /artifacts/stage4b/results/initial_selection.json

switchdoor-stage4b emit-jobs \
  --phase stabilization \
  --selection /artifacts/stage4b/results/initial_selection.json \
  --output /artifacts/stage4b/manifests/stabilization.json
```

对 24 个 stabilization jobs 同样运行 `train-job`；每个 job 必须评估 epoch 20/40 的
raw 与 EMA，共 96 份 metrics。随后把 300+96 的完整 roster 传给 final selection 和 lock：

```bash
ALL_METRIC_ARGS=()
while IFS= read -r metric; do
  ALL_METRIC_ARGS+=(--metric "$metric")
done < <(find /artifacts/stage4b/metrics -type f -name '*.json' | sort)

switchdoor-stage4b select-final \
  --initial /artifacts/stage4b/results/initial_selection.json \
  "${ALL_METRIC_ARGS[@]}" \
  --output /artifacts/stage4b/results/final_selection.json

switchdoor-stage4b lock-selection \
  --final /artifacts/stage4b/results/final_selection.json \
  "${ALL_METRIC_ARGS[@]}" \
  --artifact-root /artifacts/stage4b \
  --runtime config/runtime.server.json \
  --training-scales /artifacts/stage4b/audits/training_scales.json \
  --output /artifacts/stage4b/audits/selection_lock.json

switchdoor-stage4b development-capsule \
  --selection-lock /artifacts/stage4b/audits/selection_lock.json \
  --output /artifacts/stage4b/results/stage4b_development_capsule.json
```

CLI 会拒绝缺失、重复、错 seed/arm/epoch、不同 scale receipt、oracle/blind lineage 不配对
、逐指标 root 分母不完整、无法从 metrics 重算出的 winner，或与真实 checkpoint/job receipt
不一致的指标。建 lock 时会从冻结 Stage 4 train rows/latents 重算四个尺度，逐 job receipt
与 checkpoint 核对其实际数值，从 train rows 推导 readout 样本数，并按登记 sampler/seed
重建完整 schedule；development capsule 只能从验证通过的 selection lock 派生。不得人工
删掉坏 seed 或手改 final selection。

## 3. 锁定后的 fresh confirmation

```bash
switchdoor-stage4b emit-jobs \
  --phase confirmation \
  --selection /artifacts/stage4b/audits/selection_lock.json \
  --output /artifacts/stage4b/manifests/confirmation.json

switchdoor-stage4b prepare-confirmation \
  --artifact-root /artifacts/stage4b \
  --runtime config/runtime.server.json \
  --selection-lock /artifacts/stage4b/audits/selection_lock.json

switchdoor-stage4b cache-confirmation-latents \
  --artifact-root /artifacts/stage4b \
  --runtime config/runtime.server.json
```

对 confirmation manifest 的 76 个 jobs 逐个执行同一 `train-job` 命令，仅把
`--manifest` 改为 `/artifacts/stage4b/manifests/confirmation.json`。manifest 会让每个 job
完整训练 40 epoch；即使 lock 选择 epoch 20，也不得把 scheduler horizon 截短。完成后：

```bash
switchdoor-stage4b freeze-confirmation \
  --artifact-root /artifacts/stage4b \
  --runtime config/runtime.server.json \
  --selection-lock /artifacts/stage4b/audits/selection_lock.json \
  --output /artifacts/stage4b/audits/confirmation_freeze.json

switchdoor-stage4b evaluate-confirmation \
  --artifact-root /artifacts/stage4b \
  --runtime config/runtime.server.json \
  --freeze-receipt /artifacts/stage4b/audits/confirmation_freeze.json \
  --output /artifacts/stage4b/results/confirmation_raw.jsonl

switchdoor-stage4b score-confirmation \
  --input /artifacts/stage4b/results/confirmation_raw.jsonl \
  --output /artifacts/stage4b/results/stage4b_confirmation_capsule.json \
  --artifact-root /artifacts/stage4b \
  --freeze-receipt /artifacts/stage4b/audits/confirmation_freeze.json
```

`freeze-confirmation` 会逐一 strict-load 每个 job 登记的 epoch 20/40（若适用也包括 EMA）
checkpoint；receipt 中列出但实体缺失、仍为初始化、非有限或 lineage 不一致都会失败。

有科学偏差时，每项另加 `--deviation '<简短描述>'`；工程路径/GPU 调整不算科学偏差。

## 4. 回传与适配边界

只向本地转达：

- `stage4b_development_capsule.json`
- `stage4b_confirmation_capsule.json`

roots、RGB、latents、逐 cell/seed 记录、checkpoints、服务器路径和日志均留在服务器。
服务器可调整依赖、GPU/Slurm、device、缓存、路径和等价 batching，但不得改变模型输入、
job/seed block、optimizer update 数、选择规则、fresh-root 隔离、固定分母或 scorer 语义。
