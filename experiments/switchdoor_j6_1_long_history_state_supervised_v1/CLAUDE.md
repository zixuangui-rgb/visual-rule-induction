# 给服务器 Claude Code 的 J6.1 交接

先读 `EXPERIMENT_PROTOCOL.zh.md`，再读唯一机器可读科学事实源 `config/experiment.json`。目标是完成：

```text
observed RGB history
→ frozen V-JEPA
→ 49 spatial latent/frame
→ state-supervised 16-token bridge with time/incoming-action context
→ LLM
→ two-field rule JSON
```

RGB 只供冻结 encoder 提取 observed latent，绝不能进入 LLM。不要在本轮加入 predictor、policy、规划、probe/observer 结构化文字或 EM。

## 不可自行改变的科学项

- train/dev/confirmation 的 root 数、四规则 root quartet、四个 confirmation strata 和信息隔离；
- 7–10 actions、8–11 frames 的可解长历史合同，以及 root 内 C0–C3 相同的规则无关动作脚本；
- 冻结 V-JEPA、其 checkpoint 和 `[49,768]` latent 合同；
- FULL 的每帧 16-token resampler、显式固定时间编码、incoming-action embedding 与无 temporal Transformer；
- 七字段 state target；A1 后 state head 冻结，A2/B 仍经固定 head 约束 bridge；
- A1/A2/B 的目标、更新范围、有效 batch、loss 权重和注册 epoch；
- dev arm 集合；只有 FULL projector-only 与 FULL rank-16 LoRA 可参与 recipe/epoch 选择；
- final 三个 seed、一次性 confirmation、四候选条件似然评分、root-macro edge 主指标和固定分母；
- 无性能硬门，不根据中间能力分数停掉剩余注册运行或重跑错题。

若必须改变以上内容，请明确记录为新协议或协议偏差，不要静默沿用同一 protocol ID。

## 可以根据服务器适配的工程项

- Python/CUDA/PyTorch/Transformers/PEFT 的兼容版本；
- 单卡、多卡、FSDP/DeepSpeed/Slurm/容器和启动方式；
- cache、checkpoint、日志和输出目录；
- microbatch、梯度累积、worker 和吞吐优化，只要有效 batch 与数据顺序语义保持；
- 等价的模型加载、attention、candidate scoring 和分布式聚合实现；
- 为真实服务器接口增加薄适配层和必要测试。

## 建议工作流

1. 填写 runtime 路径，运行 config 与本地 smoke tests。
2. 复用正式 RGB baseline 的 generator 与 executor，以 J6.1 注册的新 seeds 现场生成并审计全新 root quartet；训练前人工只查看 train/dev 样例，不得查看 confirmation 图片、私有状态或答案。不要寻找或复用旧实验的 episode manifest。
3. 可以预先物化并缓存全部 observed latent，以冻结统一 artifact identity；这不授权解盲 confirmation。验证帧顺序、动作、PNG 和 cache 一一对应。encoder adapter 必须报告并匹配 feature contract 中的完整预处理、原生 patch 与 7×7 pooling 路径；checkpoint 名和最终 shape 相同并不足以证明输入一致。
4. 完成 A1；保存 state head，并验证它之后没有梯度和参数变化。
5. 完成 A2；报告 held-out 七字段状态，而不是只报训练 loss。
6. 在同一 dev roots 上完成全部注册 arm；消融只报告，FULL 两 recipe 按 config 选择。
7. 冻结 `selection.json` 后，用 train+dev 完成三个 final seed。
8. 三个 seed 都完成后才一次性运行 confirmation 四 strata，保存逐题 candidate scores 和聚合报告。

## 最小训练依赖图

| 分支 | 前序 checkpoint | B 阶段用途 |
|---|---|---|
| 16-token shared | A1 `full_projector_only` → A2 `full_projector_only` | 同一个 A2 同时分叉到 FULL projector-only、FULL+LoRA、short-history 和 no-state-anchor；不要为它们重复训练不同 A1/A2 |
| 4-token | A1 `four_token_projector_only` → A2 同 arm | 只供 4-token 消融 |
| J6 interface reference | 从新初始化直接做 A2 `matched_j6_reference` | 只供 matched reference；没有 J6.1 A1 |

所有 dev B 轨迹都跑统一 4 epoch 并保存 1/2/3/4；`select-dev` 只读取两条 FULL 的 `full_history` 报告。选定 epoch 后再读取同 epoch 的消融报告。Final 的每个注册 seed 都重新完成选中 FULL 的 A1→A2→B（train+dev），B 仍保持 4-epoch 总轨迹，只保存冻结选择的 epoch。最终 `aggregate-seeds` 必须同时提供冻结的 `selection.json`。

服务器唯一必须补的模型相关薄适配层是 `module:factory` encoder factory：`factory(config, runtime)` 返回一个对象；对象暴露与 `feature_contract(config)` 完全一致的 `metadata`，并实现 `encode(image_paths) -> finite [B,49,768]`。具体 V-JEPA API、设备和 batching 由服务器决定。

仓库里的 `train_reference` 是单进程语义参考。服务器当然可以多卡运行，但必须换成真实的 DDP/FSDP/DeepSpeed 数据分片与梯度同步实现；不能只把 `data_parallel_world_size` 改大后仍让每个进程重复跑全量 reference loop。适配后记录实际有效 batch 与采样方式即可，不要求某种固定 GPU 拓扑。

## 最终至少交付

- 实际环境、模型、encoder、数据和 checkpoint 身份；
- 数据/latent 审计摘要与任何协议偏差；
- A1/A2/B 的训练元数据和全部注册 dev arm 报告；
- 冻结 selection 记录；
- 三个 final seed 的逐题 JSONL、各 stratum 与 overall 报告；
- 状态保持、混淆矩阵、预测分布、配对差值与置信区间；
- 一份中文总结，严格按协议的结论边界表述。

参考代码是科学合同的可运行表达，不是假装知道服务器。若框架接口不兼容，请在不改变科学语义的前提下修复，并记录实际实现。
