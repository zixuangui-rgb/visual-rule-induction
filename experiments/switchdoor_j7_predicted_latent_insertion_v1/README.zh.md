# J7：predicted latent 配对插入实验

这是一个**不训练模型**的 follow-up 实验。它复用已经完成的 J6 接口与 J2f
predictor，只回答一个问题：把真实 query 后继 latent 换成 predictor 生成的 latent
后，LLM 读出 SwitchDoor 隐藏规则的能力会损失多少？

唯一科学事实源是 [EXPERIMENT_PROTOCOL.zh.md](EXPERIMENT_PROTOCOL.zh.md) 和
`config/experiment.json`。服务器 Agent 的任务边界见 `CLAUDE.md`。

## 最简数据流

```text
observed support H0,H1,H2 ──> frozen J2f predictor ──> Q1_hat,Q2_hat

observed query Q0,Q1,Q2 ────────────────────────────┐
Q0,Q1_hat,Q2_hat ───────────────────────────────────┼─> frozen J6 projector
Q0,Q1,Q2_hat_given_Q1 ──────────────────────────────┘   -> frozen LLM
                                                        -> 4 个规则候选打分
```

在三个 query 条件中，support 只用于构造 predictor context；`observed_support`
是唯一例外，它把 `[zH0,zH1,zH2]` 直接交给 projector+LLM，用于复现 J6 和诊断
support/query 域偏移。任一条件下 LLM 都只收到该条件规定的三个 latent soft-token
块、两次固定的 `INTERACT` 文本以及 J6 prompt；不会收到 RGB、observer JSON、
probe 输出、规则标签、ID 或路径。

## 包含什么

- 从现有 J6 confirmation 数据重建 support/query 配对 panel；
- 用三个冻结 J2f checkpoint 生成 open-loop 与 teacher-forced latent；
- 用三个冻结 J6 final projector 做完整 `3×3` 交叉推理；
- 以 root 为独立单位汇总 edge/full-rule exact 和配对 bootstrap CI；
- 不增加 LLM 调用的 latent MSE、copy-normalized R² 和四轨迹 nearest-retrieval
  诊断；
- 核心合同测试。

本包不包含新训练、checkpoint 文件、V-JEPA 权重或服务器启动器。J2f predictor
架构已作为 state-dict-compatible 实现包含在包内；服务器只需提供三个已注册 hash 的
checkpoint，无需依赖开发机父目录中的 J2a/J2f 源码。

## 服务器运行顺序

服务器上的路径、依赖、并行方式与显卡拓扑由执行 Agent 适配。参考安装为：

```bash
pip install -e /path/to/repository/root
pip install -e /path/to/switchdoor_j6_direct_observed_latent_sft_v1
pip install -e /path/to/switchdoor_j7_predicted_latent_insertion_v1
```

然后：

1. 把 `config/runtime.example.json` 当作路径清单，填写现有 J6/J2f artifact 路径；
   它不是被 CLI 自动读取的启动配置。三个 J6 checkpoint hash 必须在首次 J7 推理前
   从已完成的 J6 artifact 记录中固定；
2. `prepare-panel`，得到 `panel.jsonl` 与 `panel_receipt.json`；
3. 对三个 J2f seed 各运行一次 `predict`，再运行 `diagnose-latents`；
4. 对三个 J6 seed 各运行一次 `evaluate-projector`，每次传入三个 prediction
   receipt；三个作业可并行；
5. 对 evaluation 根目录和三个 latent diagnostic JSON 运行 `summarize`。

查看完整参数：

```bash
python -m j7_predicted_latent --help
python -m j7_predicted_latent predict --help
python -m j7_predicted_latent evaluate-projector --help
```

执行 Agent 可以替换模型加载 API、分布式方式、batch 与输出目录，但不得改变
panel、四条件定义、冻结 checkpoint、四候选 scorer、3×3 crossing、固定分母或
root 级汇总。

## 正式输出

- panel 与 receipt；
- 三个保持 predictor 原始 float32 数值的 prediction bundle、receipt，以及可由绑定的
  逐题 rows 现场复算的 latent diagnostic JSON；
- 24 个 evaluation cell 的原始 `predictions.jsonl` 与 `report.json`：
  - observed support：3；
  - observed query：3；
  - teacher-forced query：9；
  - open-loop predicted query：9；
- 一个 `summary.json`；
- 一份服务器实际环境、artifact 绑定与任何等价工程适配的 Markdown 说明。

没有性能门。分数低或 CI 跨零都必须完整跑完并如实报告；只有数据、配对、模型
身份、分母或非有限计算等有效性问题需要修复后补齐原冻结集合。
