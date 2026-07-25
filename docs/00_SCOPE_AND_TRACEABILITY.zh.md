# 范围与决策可追溯性

## 1. 文档目的

本文区分三种内容：会议已经形成的高置信方向、用户在后续讨论中批准的近期实验选择、以及实现为使协议可执行而必须补齐的工程约束。这样可以避免把会后设计误写成会议原话，也避免服务器执行者把工程适配误当成可以改变科学问题的授权。

机器可读的正式真值源是 `../config/protocol.json`。本文用于解释来源，不覆盖该文件。

本 v1 还把两份本地上游依据作为可校验 provenance 固定在 protocol 中：

- 实验计划：`jepa_latent_program/docs/07_Qwen原生视觉隐藏规则推断基线实验计划.md`；
- 人工校订会议纪要：`jepa_latent_program/meetings/2026-07-23_1427/00_会议纪要_人工校订.zh.md`。

两者的相对路径和完整 SHA-256 以 `config/protocol.json` 的
`provenance` 字段为准。`validate`、数据准备和 release freeze 必须从
`server.repository_root` 重新读取这两个文件并逐字节核对；任一文件缺失或
hash 不符都应 fail closed。当前 protocol 同时由
`config/protocol.lock.json` 锁定；不要从本文手抄 hash 作为第二套真值。

## 2. 会议的高置信方向

依据 `../../../meetings/2026-07-23_1427/00_会议纪要_人工校订.zh.md`，本实验继承以下方向：

1. 第一读取点不训练，先使用已有预训练多模态模型做小范围裸测。
2. 近期先判断是否能从交互 history 中提取显式规则。
3. 显式规则不应只是好看的解释；它必须对后续行为或预测产生可执行影响。
4. 视觉/表示、LLM、开放代码生成和视频生成不要在首个实验中全部混合，否则失败来源无法定位。
5. 若路线有信号，再制作少量监督数据并比较训练前后。
6. 近期目标是快速得到能影响后续项目方向的证据，而不是立刻实现完整世界模型。

会议没有高置信锁定：

- Qwen3.5-2B 或任何精确模型型号；
- 0.5B、2B、3B–8B 等精确参数量；
- Switch-Door 环境；
- JEPA、DINO 或具体 encoder；
- JSON 作为唯一规则格式；
- LoRA 数值配方；
- 服务器节点、GPU 型号或数量；
- EM、双向联合训练或视频 decoder。

特别需要保留的证据边界是：录音中的 JEPA/DINO 只能作为中置信读音候选，不是已经决定采用的组件。本实验不使用 JEPA，并不代表会议决定放弃 JEPA。

## 3. 会后批准的近期实验选择

上游计划 `../../../docs/07_Qwen原生视觉隐藏规则推断基线实验计划.md` 和用户后续批准把会议方向收敛为：

- 唯一正式模型：`Qwen/Qwen3.5-2B`；
- 唯一正式 revision：`15852e8c16360a2fea060d615a32b45270f8a8fc`；
- 环境：确定性 7×7 Switch-Door；
- 输出：两个固定字段、四种配置；
- 主比较：同一 base 的完全冻结裸测与语言主干 LoRA；
- 视觉 encoder 与 connector 全部冻结；
- 本轮完全不引入 JEPA；
- 按 scenario group 配对生成、切分和统计；
- 使用 final holdout、负对照、private probes 和 rule-use probe；
- 在 G0–G4 通过的前提下，即使 frozen 分数低，也继续到 G5；G5 通过后完成 LoRA。

最后一项是用户当前决定对会议中“裸测有信号后再训练”这一原始条件的显式覆盖。目的不是无条件宣称训练有意义，而是获得同一任务下完整、配对的训练前后证据。

## 4. 实现层补齐的合同

为使实验可以无歧义执行，当前协议进一步冻结：

- `INTERACT` 只作用于 agent 脚下的开关；否则为确定性 no-op；
- 墙、边界和关闭的门阻挡移动，并产生确定性 no-op；
- 两扇门初始关闭；
- 正式 history 允许 5–8 个动作，当前模板实际产生 5 或 7 个动作，并且必须通过四规则穷举而唯一可辨识；
- 同一 group 的四配置必须具有完全相同的最终 public state 和最终 PNG hash；
- 32 张 perception fixture、4/64/16/32 个 calibration/train/dev/final group；
- renderer、Prompt、JSON Schema、解码、LoRA 配方、seeds 和门槛；
- Stage A、G5、Stage B 的严格顺序；
- 组级 paired bootstrap 和固定决策标准。

这些不是会议原话，而是为了避免不可辨识、数据泄漏、伪重复、终帧捷径和结果后调参而增加的实验设计约束。
其中“用与可见 history 精确不相交的 held-out state/action 验证”是把会议的
“规则必须影响后续行为”操作化为可证伪指标的会后设计，不应反向写成会议
已经逐字决定的技术细节。

## 5. 本实验允许的声明

允许的核心声明只有：

> 在固定四配置 Switch-Door 合成环境、冻结输入输出合同和未见 scenario group 上，Qwen3.5-2B 的原生视觉路径是否支持从动作对齐 RGB history 推断两个隐藏规则参数，以及语言侧 LoRA 是否带来留出集增益。

可以根据诊断结果进一步描述：

- 单帧视觉读取是否达到预设门槛；
- symbolic Oracle 是否说明任务与 Prompt 可解；
- Normal 是否优于 Blank、Final-only 和 Cross-episode 三个强负对照，并另外报告 Action-shuffle 动作依赖诊断；
- 预测规则能否在固定 executor 的私有状态—动作探针上复现真值；
- 显式规则能否影响 Qwen 自身的轻量下一状态预测。

## 6. 禁止的声明

当前数据不支持以下结论：

- “解决了 ARC-AGI-3”；
- “模型掌握了通用游戏世界模型”；
- “实现了开放式视频到代码”；
- “JEPA 已被证明有用或无用”；
- “EM 或双向联合预训练成立”；
- “executor 正确等同于 Qwen 会使用规则”；
- “2B 的负结果否定更大 VLM 或整个方向”；
- “同一 group 的四条 episode 或每条 episode 的 20 个 probes 是独立样本”。

## 7. 文件优先级

发生描述冲突时，按以下优先级处理：

1. 用户对当前 v1 的明确批准和 `config/protocol.json`；
2. 与 protocol 同一 release signature 的 Schema、Prompt 和 renderer；
3. 本目录的合同文档；
4. 上游实验计划；
5. 会议纪要；
6. 其他早期草案、聊天摘要或实现注释。

实现若无法满足高优先级文件，不得用低优先级描述覆盖；应登记 blocker 或提出新协议版本。

在代码层，`config/protocol.json` 是机器可读的科学真值源，`src/switchdoor_mvp/world.py` 是状态转移的执行语义。二者不是可以互相覆盖的两份定义：测试必须逐项交叉验证它们一致；任何不一致都是 release blocker。

`src/switchdoor_mvp/reference_adapter.py` 是当前 v1 的推荐 12 阶段执行映射，
但它不能提高优先级或改写 protocol；服务器只可按
`10_REFERENCE_ADAPTER.zh.md` 做环境接线。`gate_validation.py` 必须从底层
evidence 重算 G0–G4，任何手写 PASS 都不构成更高优先级证据。
