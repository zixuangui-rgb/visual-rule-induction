# 给服务器 Claude Code：J6.4 执行合同

先阅读 `EXPERIMENT_PROTOCOL.zh.md`、`config/experiment.json` 和共享 core README。

shared `config/suite.json` 与 `prompts.py` 是共同训练事实和模型输入 prompt 的唯一来源；本包 config 只含 J6.4 方法变量。不要在服务器 adapter 中另写 prompt、schedule、loss reduction 或 receipt 逻辑。

## 任务

将本包的 `j64.multitask_qformer` plugin 接入服务器已有 Qwen3.5-9B/V-JEPA/LoRA 训练栈，完成三个注册 seed，保留原始日志、checkpoint receipt 和全量预测。对照直接使用 suite 的 `common.global16_reference`，禁止在本包重复训练。

## 不可自行改变

- observed `[49,768]` latent、global-16 history 接口与禁止输入；
- frame ID/record key/root-block key 只作宿主查找或loss分组，不得tokenize；
- common reference 身份、三个配对 seed、相同原始初始化/数据顺序；
- generation 1.0、ITC 0.25、ITM 0.25；
- 同 root、单事实、可由 visible evidence 判定的 hard negative；
- multi-positive relation 与正负1:1 ITM；
- ITC/ITM文本侧使用同一冻结LLM `hidden_states[-2]`、target-token均值和stop-gradient；
- auxiliary heads 只在 alignment 存在；
- alignment 2 epoch、rule SFT 5 epoch；
- 因子均衡规则 loss/候选评分、固定分母与 confirmation 隔离；
- 不得根据性能提前停止、续训、换负例或重跑错题。

若必须改变上述任一项，记录为新协议或明确偏差，不得静默沿用 J6.4 名称。

## 可以按环境适配

依赖版本、模型加载接口、模型缓存、数据/输出路径、单卡或多卡、FSDP/DeepSpeed/Slurm、attention backend、microbatch、梯度累积、worker、混合精度及等价的向量化实现。backend 只实现 core `TensorBackend` 的张量步骤；适配不得改变有效 batch、optimizer update 数、loss 或配对数据语义。

## 必须交付

- 实际 runtime/environment 记录；
- 三个 treatment checkpoint 与 shared-core training receipts；
- alignment/final checkpoint 的 method metadata 均须记录 `train_only_heads_exported=false`；
- alignment generation/ITC/ITM loss 和辅助诊断；
- confirmation 授权后每题四候选的两个值span分数与预测；
- root级主/辅指标、四个strata、配对差和95% CI；
- invalid/missing/non-finite 数量与任何协议偏差。

低分是结果，不是运行失败。不要添加任何能力门槛。
