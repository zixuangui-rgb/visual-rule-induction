# 外部依赖与未随包提供的工件

本包定位为便于分享的“源码与证据版”，不是包含全部模型权重和中间张量的离线镜像。

## 1. 共同外部模型

两个 V-JEPA 实验绑定：

```text
model: facebookresearch/vjepa2_1_vit_base_384
architecture: ViT-B/16
source commit: 204698b45b3712590f06245fbfba32d3be539812
checkpoint SHA-256: 848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d
checkpoint key: ema_encoder
```

V-JEPA 源码和 encoder checkpoint 未复制进分享包。

LLM 实验绑定：

```text
model: Qwen/Qwen3.5-9B
revision: c202236235762e1c871ad0ccb60c8ee5ba337b9a
adapter: none
precision: bfloat16
quantization: none
```

Qwen 权重和服务器推理缓存未复制进分享包。

## 2. RGB 状态表征

已包含：

- 科学协议、配置、源码和测试；
- 三个冻结 probe head；
- 正式结果、统计、审计和 confirmation 原始结果行；
- 数据身份、布局和 manifest；
- 12 张便于人工查看的 confirmation 示例图。

为控制体积，未包含完整 RGB 图片库、V-JEPA feature cache 和三个大型 probe feature tensor。
完整训练或重新抽取特征时，应按配置重新生成图片并使用上述冻结 V-JEPA 身份。

## 3. 结构化规则读取器（LLM）

已包含完整 J4C 数据包、四路公开输入、scorer-only 标签、prompts、代码和测试。

当前源工作区没有服务器正式运行产生的 J4C `responses.jsonl`、`run_meta.json` 和
`report.json`。因此包内的 88.67%、82.42% 和 38.28% 只能按服务器报告转录等级引用，不能
声称已经在本分享包内独立重评分。

## 4. 动作条件单步预测器

已包含完整 J2b 协议、配置、源码、测试、RGB 数据、结果汇总、最终审计、feature index 和
confirmation evidence receipt。

未包含 67MB 的逐帧 V-JEPA `.npy` feature cache，也未递归打包 J2a/J1 的完整训练来源和六个
冻结 J2a checkpoint。重新前向或严格重放 J2b 时，需要原项目中的：

```text
switchdoor_j2a_real_action_v1
switchdoor_j1_history_dynamics_v1
其配置登记的其他冻结依赖
```

只阅读结果和审计不需要这些外部依赖。

