# 服务器执行说明

先读 `README.zh.md`、`EXPERIMENT_PROTOCOL.zh.md` 和 `config/experiment.json`。配置是数字和科学合同的唯一事实源。

## 不可改变

- observed V-JEPA latent 主路径；不加入 RGB、probe text 或 predictor。
- A/B 同 seed 从同一 16-token initial projector 出发。
- paired example 的 latent 帧和动作完全相同。
- 两臂 alignment 与 rule SFT 的 root exposure、step、batch order 和 loss 口径相同。
- alignment 只训 projector；rule SFT 冻结 projector，只训固定 LoRA。
- train/dev/confirmation root 隔离；confirmation 不用于选择。
- 四候选语义评分、root-level 配对统计和固定分母。
- 无性能门。

## 可以适配

- 绝对路径、CUDA/驱动/依赖兼容、attention backend。
- micro-batch、梯度累积与并行/分卡方式，但 effective batch 和总更新语义不变。
- 数据缓存、checkpoint 写盘和日志方式。
- Hugging Face/Qwen 的等价加载 API。

如果参考代码与服务器模型 API 不兼容，应写薄 adapter 并记录适配；不要为了通过接口而改变模型可见信息或训练目标。

## 运行顺序

1. `validate-config`。
2. 从正式 J6.2 数据派生 J6.3 paired alignment data；运行 `audit-data`。
3. 检查三份 initial projector 均为 16-token 合同。
4. 每个 seed 运行两臂 alignment。
5. 每个 aligned projector 运行相同 rule SFT。
6. 可在 dev 记录结果，但不改配方。
7. 六个下游 checkpoint 冻结后运行一次 confirmation。
8. 运行 `summarize`；另运行 recoverability diagnostic。

执行失败可在不改变冻结集合和科学条件的前提下修复后补跑。不得根据分数选择性漏掉 arm、seed、root 或 condition。
