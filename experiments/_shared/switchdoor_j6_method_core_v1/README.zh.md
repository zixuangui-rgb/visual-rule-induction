# SwitchDoor J6.4–J6.8 共享科学核心

本包是五个方法实验的唯一共同 Python 实现。唯一机器事实源是
[`config/suite.json`](config/suite.json)；方法包只能增加各自的 projector/head/loss，
不能复制或覆盖共同数据、预算、prompt、训练顺序和评分定义。

核心实际负责：J6.2 public/private/latent 核验；公开 observable alignment 数据派生；
完整 root block 的 2 轮对齐 schedule；projector 冻结；配对 raw rank-16 LoRA 的 5 轮
规则 SFT；语义 value-span loss 合同；四候选 token likelihood 到两字段等权评分；
checkpoint 实际字节绑定；三 seed/root 聚合；21 checkpoint registry 和一次共享
confirmation 授权。`common.global16_reference` 也由本包的
`switchdoor_j6_method_core.common_plugin:build_plugin` 唯一生成。

包内已经提供可直接运行的
`switchdoor_j6_method_core.reference_backend:build_backend`：它加载注册的
Transformers/Qwen 与 PEFT，执行 soft-prefix、所有五种方法目标、2+5 轮优化、checkpoint
和四候选字段 token likelihood。服务器可以替换窄 `runner.TensorBackend` 以适配分布式
执行；CUDA、精度、device map、microbatch、路径和缓存均是工程项，但不得自行
重排/重采样、改 loss/分母、把 host frame ID 或监督答案写进模型输入、改训练阶段或
增加性能门控。

正式模型可见 alignment 文本只有 local `frame_indices`、`incoming_actions` 和
`question`；`frame_ids` 只用于宿主侧 latent lookup。teacher-forcing target、候选、
semantic annotations 只进入 labels/loss。core 会把 CLI 已核验的 `latent_dir` 放进
`begin_alignment` 的 host context，backend 应据此读取 `latent_frame_ids`，但不得把
路径或 frame ID tokenize 到模型输入。

最小检查：

```bash
python -m pip install -e 'experiments/_shared/switchdoor_j6_method_core_v1[test]'
python -m switchdoor_j6_method_core validate-config \
  --config experiments/_shared/switchdoor_j6_method_core_v1/config/suite.json
python -m switchdoor_j6_method_core derive-alignment \
  --config experiments/_shared/switchdoor_j6_method_core_v1/config/suite.json \
  --data-dir /server/j62_data --latent-dir /server/j62_latents \
  --output /server/j6_suite/alignment_sources.jsonl
python -m pytest -q experiments/_shared/switchdoor_j6_method_core_v1/tests
```

正式 reference runtime 先填写 `runtime.example.json` 中的模型位置和 attestation，再由
代码现场生成每个 seed 的三种初始化；不要手写 state dict 或 RNG receipt：

```bash
python -m switchdoor_j6_method_core materialize-reference-init \
  --config experiments/_shared/switchdoor_j6_method_core_v1/config/suite.json \
  --runtime /server/j6_suite/runtime.base.json --seed 2026081601 \
  --output-dir /server/j6_suite/init/2026081601
```

该命令产生 `global16_runtime.json`、`direct49_runtime.json`、三个真实 tensor artifact、
hash receipt 和 paired stream。若使用 Hub 注册 revision，可写
`programmatically_verified`；本地 model/tokenizer snapshot 必须由服务器以
`trusted_server_attestation` 背书，或由自定义 adapter 现场核验注册 manifest。J6.7
teacher 完成后用 `bind-student-runtime` 把同 seed 的真实 teacher receipt 写入 student
runtime。reference backend 默认把缓存的 fp16 latent 转成 fp32 projector 输入；LLM
精度与 device map 仍由 runtime 适配。

alignment artifact 旁的 `method_diagnostics.json` 是跨两轮、参数持续更新期间在线累积的
`training_trajectory_diagnostics`；它脱离梯度且不进入 loss、模型选择或正式主比较，
不能解释为 final checkpoint 上的 held-out 诊断。该文件是带 hash 的非权重 sidecar，
不会被加载进 rule SFT 或最终推理 checkpoint。

`make-confirmation-registry` 强制要求 `--panel-status`，取值只能是
`protocol_frozen_fresh`、`suite_train_selection_isolated` 或
`post_unblinding_holdout`。该状态会绑定进 registry、authorization、每份正式 report 与
最终汇总；core 不会替服务器猜测 panel 是否曾经解盲。

21个confirmation报告完成后，用一个JSON manifest列出每个recipe的三个
`report.json`，再运行。输入文件或JSON键的顺序不影响结果；core会按注册recipe顺序
重排并核验恰好21份报告：

```bash
python -m switchdoor_j6_method_core aggregate-suite \
  --config experiments/_shared/switchdoor_j6_method_core_v1/config/suite.json \
  --checkpoint-registry /server/j6_suite/checkpoint_registry.json \
  --confirmation-registry /server/j6_suite/confirmation_registry.json \
  --confirmation-authorization /server/j6_suite/confirmation_authorization.json \
  --reports-manifest /server/j6_suite/reports_manifest.json \
  --output /server/j6_suite/suite_report.json
```

`smoke_backend` 只验证科学 runner 的调度和 receipt，正式模式会拒绝它；正式入口是
上面的 reference backend。真实 Qwen/V-JEPA 服务器训练仍需在服务器执行，代码测试
本身不代表性能结果。
