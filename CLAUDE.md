# 给服务器 Claude Code 的任务说明

## 你的目标

在真实服务器环境中完成本包定义的 Qwen3.5-9B 动态 RGB 隐藏规则实验：

1. 使用已经冻结的 `r896__salient__operational` 视觉 condition；
2. 生成并审计全量数据；
3. 完成 bare thinking-off 主基线和 bare thinking-on 参考；
4. 在嵌套 train subset 训练候选，仅用 dev 选择配方/checkpoint epoch；
5. 以相同 3-epoch 调度训练三个最终 LoRA seed，并只评估被选中的 epoch
   checkpoint；
6. 在所有 final、controls、rule-use 和 static-retention 上完成预测；
7. 所有 final 预测封存后统一评分并生成报告。

先完整阅读 `EXPERIMENT_PROTOCOL.zh.md` 和 `config/experiment.json`。代码是可修改
的参考实现；科学合同不是环境建议。

请从完整仓库 checkout 运行并采用 editable install（或 `PYTHONPATH=src`）；
`config/` 与 `prompts/` 是运行时唯一事实源，不要只复制 wheel 或维护第二份副本。

## 已完成的视觉选择

实验负责人已报告上一阶段结果：
`r896__salient__operational` 的 `full exact=88.9%`，且为所比较组合中的最高值。
本包已在 `config/experiment.json` 中固定该 condition。上游原始成绩 artifact
未包含在本包中，所以该数值属于 owner-reported provenance，而不是本包现场
复算；也不构成统计显著性声明。

服务器无需也不得再次选择视觉接口。正式流程从
`validate-config --require-resolved-profile` 开始，然后生成一套全新的动态
数据。裸模型、LoRA、thinking 参考、controls、rule-use 和 retention 必须全部
使用同一 condition。

## 不可静默改变

- pinned 模型和 revision；
- 上一阶段产生的唯一视觉 condition；
- 模型可见输入的内容、帧顺序和动作对齐；
- split 成员、角色和 group 数；
- final 信息隔离；
- bare-off 与 LoRA-off 的匹配关系；
- rule-only、assistant-completion-only 的训练目标；
- vision/connector/embedding/lm_head 冻结和 language-only LoRA；
- 未量化 BF16 正式协议；
- effective batch、3-epoch 调度 horizon、所选 checkpoint epoch、seed、优化器
  和配方选择规则；
- LoRA 注入前的初始化 seed；环境兼容参数不得改写训练步数、loss、调度器或
  数据曝光量；
- 无重试、固定分母、主指标和 root-family-paired bootstrap；
- scorer/prediction 的公开输入 payload SHA-256、prompt bundle SHA-256 与
  adapter artifact fingerprint 绑定；
- prompt bundle 的配置内预注册 SHA-256，以及 `raw_text` 到 `answer_text`
  的冻结提取规则；
- rule-use probe 所用完整主预测 artifact 的 SHA-256；build 与 score 时必须
  是同一份 source，LoRA source 同时绑定同一 selection record；
- processor 的 image/tokenizer/special-token/chat-template 接口、base model
  config、已审计 dataset identity 和 epoch-checkpoint receipt 绑定；
- 训练和推理前复核实际 PNG bytes 与内容寻址文件名一致；
- 所有注册 LoRA seed 全部报告；
- 模型性能不得触发提前停止。

若必须改变以上任一项，请把它登记为新的 protocol 或明确 protocol deviation，
不要继续使用本实验名并假装可直接比较。

## 可以按服务器现实调整

- Python/CUDA/PyTorch/Transformers/TRL/PEFT 的兼容版本；
- 具体模型加载类和 chat-template 兼容代码；
- 单卡、多卡、TP/DP/FSDP/DeepSpeed；DeepSpeed 只能处理并行/内存，不能另行
  定义 optimizer、scheduler、有效 batch、梯度裁剪或精度；
- micro-batch 与 gradient accumulation 的实现方式；
- attention backend、checkpointing、容器、Slurm；
- 缓存、日志、数据和 checkpoint 路径；
- 保持数值输入等价的视觉特征缓存；
- 批量推理和断点续跑实现。

不要把 GPU 数量、目录、缓存方式或某个库的内部 tensor 名称变成科学硬门。
记录最终实际环境、吞吐、峰值显存和所有有意义的偏差即可。
参考 CLI 把 `accelerator.num_processes` 解释为 DP replica 数，因此直接拒绝
训练 load kwargs 中的 `tp_plan`/`device_mesh`。若实际采用 TP/PP 混合并行，
请只改 runtime audit，使它读取真实 DP group；不要删除有效 batch 校验。
matched arms 应尽量使用同一推理软件环境。确因拓扑不同产生的
`loader_environment_sha256` 差异必须在报告中列为 deviation；同一 run 内禁止
混用多个 loader environment。

## 合法停止条件

只有会破坏结论的问题才应先修复：

- 数据不可唯一求解或标签/executor 不一致；
- split 泄漏、public input 泄漏答案；
- frame/action 错位或处理器漏图；
- base/adapter 身份错误；
- prompt、调度 horizon 或 checkpoint 身份错误；
- LoRA 训练到了禁止组件；
- 输出丢失导致固定分母不完整；
- final 被提前用于选择。

低准确率、恒猜、oracle 低、parse 低或 LoRA 没提升都不是停止条件。

## 必须交付

- 冻结的 experiment config 及其中记录的视觉 condition 选择依据；
- 数据审计摘要、各 split manifest、完整 manifest registry 与派生 receipt；
- 实际模型/processor revision、环境和 LoRA trainable-module 清单；
- experiment config、每条输入和每个 adapter 的 SHA-256 身份记录；
- 每个 adapter/checkpoint 的训练身份记录（训练模式、seed、rank、学习率、
  schedule horizon、checkpoint epoch），并在选参和主评分时复核；
- processor-interface、model-config、loader-environment 和 checkpoint-record
  SHA-256；
- prompt bundle、实际 Trainer 科学参数和 DeepSpeed 配置的 SHA-256 审计；
- 每个注册 run 的原始输出、请求身份和完成状态；
- dev 配方选择表；
- bare 与三个 LoRA seed 的全部 final 分数；
- thinking-on 三个 seed 的单独参考结果；
- controls、donor agreement、rule-use、static retention；
- root-family-paired bootstrap 数据和最终报告；
- 所有 protocol deviation。

遇到框架兼容问题时优先修改 backend/training 适配层，不要改数据、prompt、评分
或实验问题。任何自动化脚本都不得根据模型分数停止剩余预注册实验。
参考 CLI 要求每次训练使用空目录，并在训练后生成 1/2/3 epoch checkpoint
清单。若服务器实现显式断点续训，必须先验证原 setup、权重、optimizer、
scheduler、数据顺序和 global step 身份，不能先覆盖 setup 再把旧权重当新运行。
