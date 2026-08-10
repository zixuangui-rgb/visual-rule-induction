# 给服务器 Claude Code：J6.5 执行合同

先阅读 `EXPERIMENT_PROTOCOL.zh.md`、`config/experiment.json` 和共享 core README。

shared `config/suite.json` 与 `prompts.py` 是共同训练事实和模型输入 prompt 的唯一来源；本包 config 只含 J6.5 方法变量。`semantic_atom_target.txt` 仅定义冻结语义监督目标，不能替代或修改 alignment/rule prompt。

## 任务

将 `j65.semantic_embedding` plugin 接入服务器真实 Qwen3.5-9B/V-JEPA/LoRA 栈，完成三个注册 seed。对照直接使用 `common.global16_reference`，禁止重复训练。

## 不可自行改变

- observed `[49,768]` latent、global-16 history与禁止输入；
- frame ID/record key/root-block key 只作宿主查找或loss分组，不得tokenize；
- common reference、配对初始化/数据顺序和三个seed；
- 注册 atom fields 与显式 evidence frame indices；
- 同一冻结LLM、`hidden_states[-2]`、value字符span pooling、L2和stop-gradient；
- generation 1.0、semantic 0.25；不得加入ITC/ITM/reconstruction；
- semantic head只在alignment存在；
- alignment 2 epoch、rule SFT 5 epoch；
- 因子均衡规则loss/候选评分、固定分母和confirmation隔离；
- 不得根据性能提前停止、续训、换target或重跑错题。

若必须改变这些科学项，记录为新协议或明确偏差，不得静默沿用J6.5名称。

## 可以按环境适配

依赖、模型/hidden-state API、target cache格式与路径、单/多卡、FSDP/DeepSpeed/Slurm、attention backend、microbatch、梯度累积、worker、混合精度和等价vectorized实现。backend 只实现 core `TensorBackend` 的张量步骤；必须记录实际模型/tokenizer revision及target cache身份。

## 必须交付

- 实际 runtime/environment；
- 三个treatment checkpoint和shared-core training receipts；
- alignment/final checkpoint 的 method metadata 均须记录 `train_only_heads_exported=false`；
- generation/semantic loss，逐field cosine与预测方差；
- target cache的模型、prompt、layer、span与identity记录；
- confirmation授权后每题四候选分数和预测；
- root级主/辅指标、strata、配对差与95% CI；
- invalid/missing/non-finite和协议偏差。

低分或表示塌缩是结果，不是运行失败。不要添加能力门槛。
