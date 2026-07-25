# 实验来源与批准决策记录

## 1. 作用和边界

本文是 `visual-rule-induction` 仓库内唯一由
`config/protocol.json::provenance` 直接绑定的人类可读来源与决策记录。它把
早期会议方向、会后批准的实验选择和实现层补充约束分开记录，使服务器只需
克隆本仓库即可验证实验身份。Prompt、Schema、renderer 和执行源码仍作为
各自独立的科学来源逐文件进入 preparation/release 哈希。

本文不是会议逐字稿，也不替代机器可读协议。真正控制模型、数据、训练、评测
和停止条件的唯一真值源是 `../config/protocol.json`。若本文与协议冲突，以
协议及其 release lock 为准，并将冲突登记为 blocker。

原始会议纪要和早期实验计划不属于模型输入、训练数据、评分输入或服务器运行
依赖。它们可以由研究团队在受控位置私下保存，无须复制到服务器或公开仓库。

## 2. 原始来源身份

本记录由以下两份本地研究材料整理而来。这里只保留文件身份和内容摘要，不
包含原文：

| 来源 | 原文件名 | SHA-256 |
|---|---|---|
| 早期实验计划 | `07_Qwen原生视觉隐藏规则推断基线实验计划.md` | `bd03ea943014570d59514c891cd5fc3df535af00066a2408902e5f8fd77fe540` |
| 人工校订会议纪要 | `00_会议纪要_人工校订.zh.md` | `d2e8b9c820d08cc7be2a6a854bc3f81504074d7a04801e60b8404aaab45d3ce0` |

上述哈希只用于研究档案追溯，不构成服务器必须取得原文件的要求。服务器只
校验本文自身的路径和哈希。

## 3. 会议形成的高置信方向

会议能够支持的近期方向是：

1. 第一轮先使用已有预训练多模态模型裸测，不从头训练。
2. 优先判断能否从交互 history 中提取显式规则。
3. 显式规则必须对后续预测或行为产生可验证影响，不能只是一段解释文字。
4. 初期不要同时混入视觉表示、LLM、开放代码生成和视频生成等全部模块。
5. 若路线有信号，再制作少量监督数据比较训练前后。
6. 近期目标是快速获得能影响下一步项目决策的证据，而不是立即完成世界模型
   或 ARC-AGI-3 系统。

会议没有高置信锁定具体 Qwen 型号、参数量、Switch-Door、JEPA/DINO
checkpoint、JSON 格式、LoRA 配方、GPU 数量、EM 或视频 decoder。

## 4. 会后批准的本次实验选择

为了把上述方向收敛为可执行 MVP，当前 v1 进一步批准：

- 唯一正式模型为 `Qwen/Qwen3.5-2B`，使用协议固定的精确 revision；
- 任务为确定性 7×7 Switch-Door；
- 只推断两个固定规则字段形成的四种配置，不做开放代码生成；
- 主比较为同一 base checkpoint 的完全冻结 RGB baseline 与语言侧 LoRA；
- 视觉 encoder 和 connector 全程冻结；
- 本轮不引入 JEPA、DINO、自定义 projector、EM 或视频生成；
- 数据按 scenario group 配对生成、切分和统计；
- 使用 final holdout、负对照、private probes 和 rule-use probe；
- G0–G4 通过后完成 Stage A；随后运行 G5，G5 通过后完成三个 LoRA seed。

最后一项是为获得完整配对证据而批准的当前协议选择，不应误写成会议原话。

## 5. 为保证可证伪性增加的实现合同

下列约束来自会后实验设计和工程审计，而不是会议逐字决定：

- 每条 history 必须通过四规则穷举 replay，且只兼容一个规则；
- 同一 scenario group 包含四种规则，split 和 bootstrap 以 group 为单位；
- final frame 在组内规则间保持相同，避免终帧捷径；
- public、trainer 和 scorer 数据权限隔离；
- private probes 与可见 history 的执行输入签名严格不相交；
- Stage A 必须发生在任何 optimizer step 之前；
- checkpoint 只由 dev 选择，final 不得用于调参；
- 协议、Prompt、Schema、renderer、执行源码和运行证据进入 release signature。

这些约束用于控制不可辨识、泄漏、伪重复、结果后调参和环境漂移风险。

## 6. 声明边界

本实验最多支持以下结论：

> 在固定四配置 Switch-Door 合成环境、冻结输入输出合同和未见 scenario
> group 上，Qwen3.5-2B 是否能从动作对齐 RGB history 推断两个隐藏规则
> 参数，以及语言侧 LoRA 是否带来留出集增益。

无论结果如何，都不能据此声称解决 ARC-AGI-3、证明 JEPA 有用或无用、实现
开放程序综合、验证 EM/视频生成或证明通用游戏理解。

## 7. 运行时政策

- 本文件必须随仓库存在，并由 `config/protocol.json::provenance` 记录路径
  和 SHA-256。
- 原始会议纪要和早期实验计划不得作为服务器运行的隐式外部依赖。
- 修改本文件会改变 protocol/release 身份；必须同步更新协议、协议锁、测试
  和正式数据证据。
- 服务器的 `repository_root` 应指向当前独立仓库 checkout，而不是早期
  `jepa-cdx` 工作区。
