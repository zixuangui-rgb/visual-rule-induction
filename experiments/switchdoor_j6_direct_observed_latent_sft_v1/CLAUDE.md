# 给服务器 Claude Code 的 J6 交接

请先读 `EXPERIMENT_PROTOCOL.zh.md`，再读 `config/experiment.json`。目标是完成 direct observed JEPA latent → projector → LLM → 两字段规则的两阶段监督实验。不要恢复 J4/J5 的 probe→observer JSON 主路径，也不要在本轮加入 predictor、RGB、规划或 EM。

## 不可静默改变的科学项

- 数据的 root 级 train/dev/confirmation 角色和 C0–C3 配对；confirmation 只在选择冻结后读取。
- V-JEPA encoder、Qwen 基座身份和“从原始基座开始”；encoder/base embedding/LM head 冻结。
- Stage A 只训练 projector，标签只含三个可见状态字段。
- Stage B 的两条 development recipe、候选 epoch、选择规则与三个 final seed。
- 主路径只给 LLM projected latent 和动作/任务文本，不给 RGB、probe 状态、ID、路径或答案。
- 四候选条件似然主评分、root 级 edge 指标、固定分母和四个诊断条件。
- 没有性能硬门；低分不能用来中止预定条件、删题或只挑最好 seed。

若必须改变上述任何一项，请把它记录为协议偏差或新版本，不要继续沿用 J6 v1 名称而不说明。

## 可以按服务器环境调整的工程项

- Python/CUDA/PyTorch/Transformers/PEFT 版本与兼容加载 API。
- 模型可以从本地 snapshot 加载，但必须先核验它确实对应科学配置中的 Hugging Face commit，并在 runtime 中记录同一 `local_model_revision`；训练与评估必须复用同一模型来源身份。
- V-JEPA 提取器会核验实际加载的相关 Python 模块与注册 commit 一致；这不是要求整个源码仓库 clean，不要把无关文件状态升级成启动门。
- 训练、dev 选择和 confirmation 报告必须保留同一个 `input_artifact_identity`；它只用于防止数据/latent cache 错配，不要替换成全目录发布级 hash 系统。
- 单卡、多卡、FSDP、DeepSpeed、tensor/data parallel、调度器和启动方式。
- microbatch、gradient accumulation 和 worker 数，只要保持注册的全局有效 batch。
- 缓存、checkpoint、日志和输出路径；attention backend 与等价性能优化。
- 参考训练循环或模型包装器中与服务器版本不兼容的实现细节。

`src/` 是完整参考实现，不是假定服务器拓扑的唯一实现。修改后请至少保留同等的数据审计、输入信息边界、可训练参数审计、candidate scores 和 root 级评分。

## 推荐工作顺序

1. 运行 `pytest -q` 和小型 `prepare-data --smoke-roots-per-split 1`。
2. 生成并审计正式数据。
3. 提取、缓存并审计全部 observed V-JEPA latent。
4. 用真实 Qwen/PEFT 后端各做一次最小 interface smoke：finite loss/backward、允许参数梯度、candidate scores 和 checkpoint 保存/重载；这是工程联调，不读取 confirmation 分数。随后完成 development Stage A；记录 state exact，但不要以能力分数作为停跑门。
5. 同一 Stage A projector 初始化两条 Stage B recipe，评估 1/3/5 epoch 的 dev/full_history，并用 `select-dev` 冻结选择。
6. 三个 final seed 各自从头训练 Stage A→Stage B；`train+dev` 训练与所有 confirmation 入口都传入同一份冻结的 `selection.json`，对规则任务跑正常条件和全部诊断。
7. 输出一个简洁报告，包含实际环境/并行适配、数据审计、选择过程、训练元数据、每 seed 主辅指标、控制条件、预测分布、配对区间、失败样本与结论边界。

优先修复基础设施失败并补齐同一预定样本；不要把性能不佳包装成运行失败。无需 clean Git、固定绝对路径、指定 GPU 数量或额外发布级 hash 外壳。
