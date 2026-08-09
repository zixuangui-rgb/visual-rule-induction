# 服务器 Agent 任务

请在真实服务器环境中完成 J7。先完整阅读 `EXPERIMENT_PROTOCOL.zh.md`，再按
`config/experiment.json` 运行参考实现。

## 你需要做

1. 找到已经完成 J6 实验的 formal data、observed latent cache、三个 final
   `projector_only epoch 3` checkpoint 和实际 Qwen runtime 配置；
2. 找到三个注册 J2f predictor checkpoint；架构与 checkpoint hash 已固定在本包；
3. 填写路径清单；在第一次 J7 模型调用前，从已完成 J6 artifact 记录固定三个 J6
   checkpoint SHA-256。参考代码还要求当前 J6 data/latent identity 与 J6 checkpoint 的
   training metadata 一致；
4. 生成并审计 J7 panel；
5. 生成三个 predictor bundle 和 latent diagnostics；
6. 完成三个 projector × 三个 predictor 的全部冻结推理；
7. 生成 `summary.json`，保存所有 raw predictions/report；
8. 最后写一份 Markdown，记录运行环境、实际命令、artifact 绑定、任何等价适配、完整
   结果与协议边界。服务器无需 push；把所有需要回传的内容收敛到该 Markdown，并列出
   raw artifact 的本机路径和 SHA-256。

## 不可自行改变

- 128 roots × C0–C3 的 J6 confirmation matched panel；
- 三个 query 条件中 support 只用于 predictor context；`observed_support` 是唯一把
  H0/H1/H2 直接给 LLM 的诊断条件；LLM 始终只接收当前条件规定的三个 latent；
- observed support/query、teacher-forced、open-loop 四条件的精确定义；
- 三 predictor × 三 projector 的完整 crossing；
- 冻结模型、J6 prompt、四候选 scorer、固定 512 行分母；
- root 级聚合、5,000 次 paired bootstrap 和主比较；
- 不得引入 J7 训练、性能门、看结果换 seed/prompt 或只重跑错题。

若必须改变以上任一项，请把它明确标为协议偏差或新实验，不能继续沿用 J7 正式结论。

## 可以自由适配

- Python/CUDA/PyTorch/Transformers/PEFT 兼容版本；
- 单卡、多卡、并行方式、microbatch、作业调度与恢复方式；
- 模型/缓存/输出绝对路径；
- 等价的模型加载、批量候选打分和分布式实现；
- 为实际 checkpoint 布局增加的薄适配代码。

不要因为分数低而停止。只有数据/身份/配对/分母错误、泄漏、非有限计算或运行故障需要
修复；修复后补齐相同冻结集合。
