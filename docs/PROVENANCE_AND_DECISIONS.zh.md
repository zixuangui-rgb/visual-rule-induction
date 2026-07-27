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

为了把上述方向收敛为可执行 MVP，当前 v3 进一步批准：

- 唯一正式模型为 `Qwen/Qwen3.5-9B`，精确 revision 为
  `c202236235762e1c871ad0ccb60c8ee5ba337b9a`；
- 任务为确定性 7×7 Switch-Door；
- 只推断两个固定规则字段形成的四种配置，不做开放代码生成；
- 冻结主比较为同一 base/input/Prompt/greedy decoder 下，官方 hard-switch
  thinking-on 与 thinking-off 的 scenario-group 配对比较；
- G3/G3T 固定为 frozen thinking-off，G4 固定为 frozen thinking-on；
- Stage A 两种 frozen mode 均完成六条件和 private probes；Qwen rule-use
  只在 frozen-off 与后续三个 non-thinking LoRA seed 上运行；
- LoRA 的训练、dev checkpoint 选择和 final 推理全部固定为
  non-thinking，训练增益只与 frozen thinking-off 比较；
- 视觉 encoder 和 connector 全程冻结；
- 本轮不引入 JEPA、DINO、自定义 projector、EM 或视频生成；
- 数据按 scenario group 配对生成、切分和统计；
- 使用 final holdout、负对照、private probes 和 rule-use probe；
- G0–G4（含独立 G3T 时序门）通过后完成 Stage A；随后运行 G5，G5 通过后完成三个 LoRA seed。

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

## 5.1 2026-07-27 可解性审计形成的 v2 修订

人工查看 v1 样例发现 agent 会遮住脚下开关颜色，因此旧图片不能充分支持
旧 G3 所要求的坐标和开关身份判断。这一问题使 v1 数据和结果失去作为正式
证据的资格。v2 不是改变主研究问题，而是执行以下不兼容修复：

- renderer 为被占据开关保留可量化颜色光环；
- G3 缩为三个直接可见、与规则读取有关的字段，并使用 32 个独立 layout；
- 新增 16 题 G3T 检查三帧顺序和动作—transition 对齐；
- 正式 history 同时要求符号唯一、RGB history 唯一、两规则字段各有视觉
  witness，且不存在跨标签公开输入碰撞；
- Oracle 增加完整 `world_spec`；
- prepared 审计从私有真值重新渲染每张图片，不接受仅自洽的文件哈希；
- 模型请求从冻结 Prompt/manifest 重新构造，输出改为 tokenizer-exact 有限
  候选；
- private probe 收敛为 4 个可达、规则敏感、history-disjoint 的诊断输入；
- G3/G3T 增加联合 exact 门槛，统计明确区分 group 与 seed 两层变异。

详细技术合同见 `12_V2_SOLVABILITY_REMEDIATION_AND_AUDIT.zh.md`。v1 prepared
data、prediction、attestation、checkpoint 和结论不得迁移到 v2。

## 5.2 2026-07-27 首轮结果诊断形成的 v3 修订

服务器完成的旧版9B首轮实验出现明显模式坍缩：旧 Oracle 恒定输出一类，
Normal 几乎不预测 cross-color；但该运行同时继承了 v1 的开关遮挡、
Oracle 缺少完整 world specification 和低判别力 private probe 等问题。因此
旧结果只能作为探索性诊断，不能作为确认性模型结论。

用户随后明确批准把正式 checkpoint 改为 Qwen3.5-9B，并加入 thinking
hard-switch 对照。v3 为防止把 thinking、格式能力和 LoRA 混在一起，冻结：

- thinking-off 从首 token 直接进行 tokenizer-exact 四候选 JSON；
- thinking-on 先在固定预算内生成并闭合 `</think>`，随后沿同一自回归前缀
  进入完全相同的四候选答案；
- 两种 frozen mode 都使用 greedy、无 sampling、零 retry，因而只比较固定
  decoder 下的 hard switch，不声称测得官方推荐 sampling 下的最佳能力；
- 双-mode Stage A 必须在任何 optimizer step 前全部完成和封存；正式条件按
  `normal_rgb`、`oracle_symbolic`、`blank_image`、`final_frame_only`、
  `action_shuffle`、`cross_episode` 的精确顺序运行；
- Stage A 以 `scenario_group_block` 为调度单元，每个 block 固定包含同组
  C0–C3 四条 episode；在每个 `scenario_group × condition` 内，off/on 两个
  mode block 必须相邻。32 个 final group 中严格16组 off-first、16组
  on-first，分配顺序由 `data.seeds.run_order=2026072407` 唯一确定；
- LoRA 不训练 reasoning trace，训练/dev/final 一律 non-thinking，基线预先
  固定为 frozen-off；
- 目录名中的 `2b` 和 `v1` 仅为历史遗留，不能用于判断当前 protocol identity。

正式核心 prediction 上界按宿主层的一条完整 prediction 记录计数：

```text
G3off/G3Toff/G4on           = 32 + 16 + 16 + 64        = 128
Stage A 双模式六条件         = 2 × 6 × 128              = 1536
三个 LoRA final 六条件       = 3 × 6 × 128              = 2304
rule-use                    = 4 panels × 4 × 16        = 256
Stage B dev                 = 3 × (200/20) × 64        = 1920
G5 eval + reload            = (200/10) × 16 + 16       = 336
正式核心 prediction 上界                                 = 6480
```

`6480` 不包含 `MODEL_COMPATIBILITY`，也不包含正式运行前另行计时的 `T20`
benchmark。Thinking-on 的“自由 reasoning + 有限答案”两阶段共同构成一条
顶层 prediction；后端即使为此调用两次底层 `generate`，也不能把它误当成
两条 prediction。因此 `6480` 不是底层生成函数调用次数上限。

详细合同见 `13_V3_9B_THINKING_ABLATION.zh.md`。任何 v1/v2 prepared data、
prediction、attestation、model lock、checkpoint 或 release signature 都不能
直接迁移为 v3 正式证据。

## 6. 声明边界

本实验最多支持以下结论：

> 在固定四配置 Switch-Door 合成环境、冻结输入输出合同和未见 scenario
> group 上，Qwen3.5-9B 是否能从动作对齐 RGB history 推断两个隐藏规则
> 参数；在 fixed greedy decoder 下 thinking hard switch 是否产生配对增益；
> 以及 non-thinking 语言侧 LoRA 是否相对 frozen-off 带来留出集增益。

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
