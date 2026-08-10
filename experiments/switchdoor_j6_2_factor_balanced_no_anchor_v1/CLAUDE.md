# 给服务器 Claude Code 的 J6.2 交接

先完整阅读 `EXPERIMENT_PROTOCOL.zh.md`，再以 `config/experiment.json` 作为唯一机器可读科学事实源。目标是完成：

```text
observed RGB history
→ frozen V-JEPA
→ 49 spatial latents/frame
→ 16-token projector with time/incoming-action context
→ frozen LLM with optional rank-16 LoRA
→ factor-balanced two-field rule prediction
```

本轮不加入 predictor、policy、规划、EM、RGB-to-LLM 或结构化 observer/probe 输入。

## 不可静默改变的科学项

- 配置登记的全新 train/dev/confirmation root 数、四规则 quartet、四个 confirmation strata 与固定 seed 角色；
- J6.2 内部各 split，以及 J6.2 与登记 J6.1 协议之间的 root/orbit/layout/PNG 身份隔离；
- 7–10 actions、8–11 frames、mapping/response witness 和 root 内规则无关同动作脚本；
- 冻结 V-JEPA 及 observed float16 `[49,768]` latent 合同；
- 每帧 16-token projector、固定时间编码、incoming-action embedding、普通文本动作与无 temporal Transformer；
- 四个 2×2 arm、配对初始化、同一 Stage B 数据顺序、一个 dev seed 与注册 epoch；
- Stage B 的 cosine scheduler 固定使用 5-epoch horizon；final 若选择第 1/3 epoch，只提前停止而不缩短 scheduler horizon；
- Stage A 只用三字段 JSON 的语义值训练 projector：冻结 LLM，不创建 classifier state head；
- Stage B 只用两个规则值各 50% 的 loss：不存在 state head、state loss 或 state anchor；
- projector-only 与 rank-16 LoRA 的训练范围；
- dev 选择顺序、三个 final seeds、一次性 confirmation、两个规则值 span 各占 50% 的固定四候选评分、root-macro 主指标与固定分母；
- 无性能硬门，不因低分、恒猜或某 arm 变差而跳过其余注册运行。

如果必须改变这些项目，请明确记录为协议偏差或新协议，不要继续沿用原 protocol ID 而不说明。

## 可以根据服务器调整的工程项

- Python/CUDA/PyTorch/Transformers/PEFT 的兼容版本；
- 单卡、多卡、FSDP/DeepSpeed/Slurm/容器和启动方式；
- 模型、cache、checkpoint、日志和输出路径；
- microbatch、梯度累积、worker 与吞吐优化，只要保持注册有效 batch 和 root-quartet 采样语义；
- 等价的 V-JEPA/LLM 加载、attention、candidate scoring 与分布式聚合实现；
- prior J6.1 数据目录或可信身份索引的实际位置；
- 为服务器接口增加薄适配层与必要的兼容测试。

不要把 clean Git、绝对路径、GPU 型号、单卡、某个 attention backend 或框架内部 tensor 名称变成实验启动门。

## 建议执行顺序

1. 填写 runtime，运行 config validation 和核心测试。
2. 复用正式 generator/renderer 语义，以 J6.2 新 seed 生成全量数据；不要复用旧 episode manifest。
3. 使用 runtime 登记的 J6.1 数据或身份索引，审计 root、visual orbit、layout hash 和 PNG hash 均无重叠；同时审计 J6.2 split 间隔离、每题可解性、四规则同动作脚本和固定样本数。
4. 人工只查看少量 train smoke 样例。dev/confirmation 不用于调 prompt；confirmation 标签不在选择结束前解盲。
5. 提取 frozen observed latent，核验 encoder 身份、预处理、24×24→7×7 pooling、每帧顺序和有限 `[49,768]` cache。
6. 用同一开发 seed 和逐参数 identity 相同的 raw projector 初始化建立两条起点：direct 原始起点；Stage A 后的 prealigned 起点。raw 初始化可确定性重建或共享 checkpoint；Stage A checkpoint 由两个 prealigned arm 共享。
7. 从上述两个配对起点分叉 projector-only 与 rank-16 LoRA，跑完四个 arm 的完整 5-epoch Stage B，保存第 1、3、5 epoch。
8. 在新 dev 上按配置冻结唯一 arm/epoch；负对照和 Stage A 状态诊断只报告，不参与选择。
9. 胜出方案在 train+dev 上独立训练三个 final seeds；若需要 Stage A，每个 seed 自己重跑，不共享 final seed 权重。
10. 三个 checkpoint 全部完成后，先用 `freeze-final-bundle` 冻结三个注册 seed 的成员和权重身份；随后才用同一 bundle 一次性评分 confirmation 四层，再做 seed-within-root 聚合与 root bootstrap。bundle 是防提前解盲的有效性合同，不是性能门槛。

## 实现时必须现场核验

- 规则 prompt 不含 C0–C3、结构化状态、路径或答案；
- Stage A loss mask 只覆盖三个状态值 span，并先字段内平均、再三字段等权；
- 每个 train/dev root 的一张 neutral-floor 图只供 Stage A，四种门状态组合按 split 均衡，位置由注册 seed 与 root 在合法 neutral floor 中确定性分散选择，绝不进入规则历史；
- Stage A 每个 epoch 使用全部 unique root-frame observations；先在每个 root 内平衡 `none/red/blue`，再把各 root 的平衡块循环到全局最大块长，分别报告唯一数、类内复用、root 间复用与总 occurrences；
- Stage B loss mask 只覆盖两个规则值 span，并先字段内平均、再各乘 0.5；
- JSON 键名和标点不进入上述 loss；
- 每个 Stage B 有效 batch 由完整 root quartets 组成；
- 两组 recipe 比较的 projector 起点逐参数相同，LoRA 在起点冻结后才初始化；
- Stage B 模型图和优化器中均不存在 state head/loss/anchor；
- projector-only 不更新任何 LLM 参数，LoRA arm 只更新登记的 LoRA 与 projector；
- 不重跑错题、不因能力分数改 prompt、不从评分分母移除 invalid/missing 记录。

V-JEPA 薄适配层的最小合同是：`--encoder-factory module:callable` 接收 config/runtime，返回带有匹配 metadata 与 `encode(image_paths)` 的对象；输出必须是有限 `[B,49,768]` latent。可以改服务器 API 接线，不能改 encoder/preprocess/pooling 科学语义。

## 最终至少交付

- 实际环境、模型、encoder、数据和 checkpoint 身份及有意义的协议偏差；
- 数据/新鲜度/latent 审计摘要；
- Stage A 训练与三字段 dev 诊断；
- 四 arm × 全注册 epoch 的 dev 逐题结果、汇总指标和 2×2 contrasts；
- 冻结 `selection.json`；
- 冻结三个 final checkpoint 成员的 `final_bundle.json`；
- 三个 final seed 的逐题 candidate scores、四层与 overall 报告；
- mapping/response、混淆矩阵、预测分布、配对差值和置信区间；
- 一份中文结果总结，明确区分 observed result、解释和未被测量的能力。

参考实现负责表达科学合同，不假装知道服务器环境。若 API 不兼容，请在保持上述语义的前提下修复并记录；若科学固定项确实需要变化，请先停下并把它作为新协议处理。
