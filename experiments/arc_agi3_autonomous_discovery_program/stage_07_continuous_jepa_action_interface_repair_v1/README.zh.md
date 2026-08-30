# Stage 7：Continuous JEPA Action Interface Repair

本包用于修复 Stage 6 暴露出的连续动作接口问题：完全移除 LLM/Reader/belief，直接提供受控 typed rule，
先在已暴露 roots 上完成 `2×2×2` recipe selection，再在 selection lock 之后生成真正未见过的 L2/L3
topology roots 做确认。登记 seed 会与完整 lock SHA 做 domain separation，因此实际 holdout 身份与 D4
分配在 lock 前不可物化。

正式运行前请按顺序阅读：

1. `EXPERIMENT_PROTOCOL.zh.md`：研究问题、信息边界和结论规则；
2. `config/experiment.json`：唯一机器科学事实源；
3. `CLAUDE.md`：服务器不可修改项与允许适配项；
4. `RESULT_CAPSULE.zh.md`：有限回传合同；
5. `config/runtime.example.json`：仅填写服务器路径与身份 receipts。

## 最短工作流

先安装包，再从已登记前序代码重建历史排除全集，并把生成文件及逐字节 SHA-256 填入 runtime：

```bash
cp config/runtime.example.json runtime.json
uv sync --extra test
uv run switchdoor-stage7 manifest \
  --kind historical-exclusion-union \
  --output /SERVER_INTERNAL/historical_exclusion_union.json
# 填入服务器真实路径和 receipts；不要修改 config/experiment.json
uv run switchdoor-stage7 --help
uv run pytest
```

Freeze 会要求该文件逐项等于 Stage 4B prior union、Stage 4B fresh confirmation、Stage 5 formal 与
bridge，以及 Stage 6 L2/L3 subset 重建出的全集（L2=25、L3=676）；仅提供未经解析的 digest 会失败。

正式服务器执行顺序必须保持：

```text
bind/audit
→ persist every training/trajectory work claim before its first stochastic training or model call
→ Stage 6 bounded diagnostic
→ historical training graph + frozen V-JEPA cache
→ development P-cont/V-cost training
→ complete 2×2×2 development
→ exact-replay development + score + freeze selection lock
→ reserved confirmation-recipe training
→ generate 64 unseen L2 + 64 unseen L3 D4 orbits and pair by locked index
→ run three confirmation arms
→ exact-replay confirmation + score + bounded capsules
```

Episode aggregate 不是可信输入：scorer 必须从唯一 first-final raw step artifact、独立 engine clone 与 exact
environment 重算 action、cap、completion、cost 和诊断计数。恢复执行只能复用已存在的 first-final；不能因
分数低而产生第二份 final。

参考实现提供 `TrainingJobJournal` 与 `TrajectoryJournal`。服务器 runner 必须让 journal 在调用所传
`compute` 前 create-once 发布 claim；claim-only 崩溃按 unresolved incident 失败关闭，不能重新训练或重新
采样。每个 training receipt 还必须绑定注册 `order_seed`、warm-start 后初始 model-state digest 以及
claim/first-final receipts。每个 job 在独立 worker process 入口调用
`seed_isolated_training_process(order_seed)`；并行只能跨进程，不能在同一进程用线程并行随机训练。
训练前生成的 schedule receipt、私有 latent materialization receipt（只对外暴露 digest）和训练时逐批核验后
生成的 execution receipt 必须一起进入最终 training receipt；row 顺序、离散标签、tensor 内容或 producer
任一不一致都失败关闭。

训练结束必须通过 `write_registered_final_checkpoint`（或保持同一合同的服务器适配）create-once 保存
标准 checkpoint；随后由 `validate_registered_final_checkpoint_file` 重新加载实际文件，核对文件 SHA、
登记参数 key/shape/dtype/layout schema、有限 tensor、P-cont residual scale 与 execution receipt 的实际
final model-state digest，之后才能构造 training receipt。不能只手工传入 checkpoint/state 两个 digest。

实际 CLI 子命令以 `switchdoor-stage7 --help` 为准；服务器可拆成 batch/job arrays，但不能改变科学顺序、
keys、fixed denominator 或 first-result semantics。

两阶段 replay 都必须同时输出 audit 与不含 raw data 的 source receipt。关键接口为：

```text
stage6-diagnostic
  Stage 6 的 1536 条 raw trajectories + 实际 formal score 文件
  → 只含 4 arms × 3 levels 聚合的 bounded diagnostic

development-execution-audit
  rows + raw episode traces + scientific freeze + 12×training receipt + development schedule
  → development audit + development execution source receipt

select
  development rows + full scientific freeze + development audit + development source receipt
  → immutable selection lock

execution-audit
  rows + raw episode traces + scientific freeze + lock + lock-determined 0/3/6 confirmation training receipts + schedule
  → confirmation audit + confirmation execution source receipt

score
  rows + lock + full freeze + schedule + audit + execution source receipt + explicit incident counts
  → formal score
```

`stage6-diagnostic` 会先用 Stage 6 原始 schedule 和 exact physical replay 核对完整固定 roster；其
`source_score_sha256` 是 `--source-score` 文件的逐字节 SHA-256。该诊断只描述已有 Stage 6 失败，不参与
Stage 7 recipe selection。

`development-capsule` 必须再次接收 development audit/source receipt；valid `confirmation-capsule` 必须再次
接收 confirmation execution source receipt。精确参数名与重复的 `--training-receipt` 以 CLI help 为准。

## 结果边界

本机单元测试、exact audit 和安装检查只证明参考实现可运行，不是 JEPA 结果。Development 只选择 recipe；
只有完整 unseen-topology confirmation capsule 才支持登记范围内的正式声明。模型表现差必须完整报告，
不能改成执行无效或选择性重跑。

服务器原始数据不回传。请只转达 `RESULT_CAPSULE.zh.md` 允许的两个 capsule、digest、简短环境摘要和
incident/deviation 计数。
