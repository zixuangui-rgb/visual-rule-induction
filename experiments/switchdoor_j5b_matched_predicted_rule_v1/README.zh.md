# SwitchDoor J5B：预测 latent 的配对插入实验

J5B 只回答一个问题：

> 在同一批全新 SwitchDoor 题目上，把真实后继图像经过 V-JEPA 得到的 latent，换成冻结 predictor 预测的后继 latent，会让同一个冻结 LLM 的完整规则识别率下降多少？

这不是新一轮训练。V-JEPA、三个 predictor、三个 probe 和 Qwen3.5-9B 都冻结；没有 LoRA，也没有 RGB 对照。J5B 测的是一段已经搭好的接口中，**加入 latent predictor 本身带来的误差**。

## 两个严格配对的条件

- `predicted_query_matched`：从 H0/H1/H2 支持历史和 Q0 出发，由三个冻结 predictor 分别预测 Q1、Q2，再由事前一一配对的 probe 读成三条结构化轨迹。
- `observed_query_matched`：真实 Q0/Q1/Q2 分别经过同一个 V-JEPA encoder，并由对应的三个 probe 读成三条结构化轨迹。

两边使用同一个 root、同一个样本、同一个 Q0、同样的两次 `INTERACT`、三条同 schema 记录、同一 prompt、同一模型与同一 request seed。这里匹配的是记录数、格式和轨迹长度；**不假设两边含有完全相等的独立信息量**。observed 条件需要真实未来图像，因此只是 privileged reference，不是可部署方案。

## 数据与调用量

| split | roots | C0–C3 样本 | Qwen 请求 | 用途 |
|---|---:|---:|---:|---|
| development | 8 | 32 | 64 | 只修后端、依赖和 I/O |
| confirmation | 64 | 256 | 512 | 一次性正式结果 |

正式数据已经随包生成。每个 root 恰有 C0、C1、C2、C3 四题；development 与 confirmation 以及此前登记的 J0.5–J5A 数据在 `D4 + 全局红蓝互换` 语义轨道和 PNG 字节上均不重叠。数据生成不读取 predictor、probe 或 Qwen 的表现。

## 最短执行流程

从本目录运行。当前仓库共享的 `visual_rule_baseline` 位于 `../../src`；服务器也可以按自己的环境以等价方式安装它。

```bash
export PYTHONPATH="src:../../src"

python3 -m j5b_matched summary
python3 -m pytest -q
python3 -m j5b_matched audit-data \
  --data-dir data \
  --prior-registry upstream/prior_root_fingerprints.json \
  --expect-formal

python3 -m j5b_matched materialize-assets \
  --output-dir artifacts/frozen_assets
```

三个 predictor 与三个 probe 已作为可校验的 base64 资产随包交付。V-JEPA 源码与较大的 encoder checkpoint 由服务器提供；路径、device、缓存和并行方式是工程选择，source commit 与 checkpoint SHA-256 是科学身份。

先生成 development evidence 并完成真实后端联调：

```bash
python3 -m j5b_matched export-evidence \
  --split development --data-dir data \
  --output-dir artifacts/development_evidence \
  --vjepa-source-root /path/to/vjepa2 \
  --encoder-checkpoint /path/to/vjepa2_encoder.pt \
  --probe 2026072901=artifacts/frozen_assets/probe_heads/seed_2026072901.pt \
  --probe 2026072902=artifacts/frozen_assets/probe_heads/seed_2026072902.pt \
  --probe 2026072903=artifacts/frozen_assets/probe_heads/seed_2026072903.pt \
  --predictor 2026073101=artifacts/frozen_assets/predictors/seed_2026073101.pt \
  --predictor 2026073102=artifacts/frozen_assets/predictors/seed_2026073102.pt \
  --predictor 2026073103=artifacts/frozen_assets/predictors/seed_2026073103.pt \
  --feature-cache /path/to/cache --device auto

python3 -m j5b_matched audit-evidence \
  --split development --data-dir data \
  --evidence-dir artifacts/development_evidence

python3 -m j5b_matched build-panel \
  --split development --data-dir data \
  --evidence-dir artifacts/development_evidence \
  --output-dir artifacts/development_panel
```

复制 `config/runtime.example.json` 为不提交的本地配置，并把 adapter 指向服务器实际后端。参考 runner 接受 `module:callable`；服务器也可以不用 runner，直接生成相同合同的 `responses.jsonl` 与 `run_meta.json`。

```bash
python3 -m j5b_matched run \
  --panel-dir artifacts/development_panel \
  --runtime config/runtime.local.json \
  --output-dir artifacts/development_run
```

development 只能修依赖、batch、transport、输出抽取和日志，不能根据分数更换模型、prompt、checkpoint、配对或评分。联调有效后，以完全相同的命令把 split 和输出目录改为 `confirmation`，完整运行 512 个请求，再评分：

```bash
python3 -m j5b_matched score \
  --split confirmation --data-dir data \
  --evidence-dir artifacts/confirmation_evidence \
  --panel-dir artifacts/confirmation_panel \
  --responses artifacts/confirmation_run/responses.jsonl \
  --run-meta artifacts/confirmation_run/run_meta.json \
  --output-dir artifacts/confirmation_report
```

`score` 会重新审计正式数据、evidence、history-mask、panel、响应集合和固定分母。基础设施失败需要修复后补完同一 request；模型答错、恒猜、predicted 更差或置信区间跨 0 都必须完整保留和报告，不会触发停止。

## 结果怎么读

主指标是每个 root 内先平均 C0–C3 的 `root_macro_full_rule_exact`。唯一主比较是：

```text
predicted_query_matched - observed_query_matched
```

再以 root 为单位做成对 bootstrap。负值表示在这个冻结工作点上加入 predictor 后的准确率损失；区间跨 0 只代表证据不确定，不代表两条件已经等价。

固定 DSL decoder、完整 3×3 predictor/probe 组合、history-mask、替代 query action 和固定 BFS 都是不增加 Qwen 请求的诊断。固定 BFS 的“成功”包含与 oracle gold-rule shortest action count 相等这一条件，因此只是与完整规则 exact 对齐的确定性投影，不是普通任务成功率或 learned planning。所有诊断都不会被用来事后挑 checkpoint 或删题。

## 文件导航

```text
config/experiment.json       唯一机器可读科学事实源
EXPERIMENT_PROTOCOL.zh.md    研究设计、指标与结论边界
CLAUDE.md                    服务器 Agent 交接说明
SERVER_CLOSEOUT_REQUEST.zh.md 正式运行完成后的单 Markdown 只读收尾任务
src/j5b_matched/             可运行参考实现
tests/                       合同、泄漏、统计与回归测试
data/                        已冻结的 8+64 root 数据
frozen_assets/               predictor/probe 的可验证交付件
upstream/                    包含 J0.5–J5A 的既有数据登记
```

本实验最多说明一个固定三成员 predictor→probe 接口在固定两次 `INTERACT` 查询下的插入损失。它不证明 JEPA 优于 RGB、predictor 普遍使用任意 action token、LLM 学会规划、端到端视觉闭环、开放程序综合或 ARC-AGI-3 能力。
