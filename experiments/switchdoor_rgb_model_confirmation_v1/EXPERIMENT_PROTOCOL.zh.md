# 实验协议：Switch-Door RGB 模型新鲜数据确认

## 1. 背景与定位

前一阶段已经证明，经过少量训练的视觉模型可以在既有识别数据上取得很高准确率。
但同一批数据上的高分不能区分模型是在读取动态规则，还是利用了训练题相似性、静态
捷径、类别先验或输出格式。本协议因此不再训练，也不根据 confirmation 结果挑模型
或 checkpoint，而是对服务器事先选择的模型做独立的新鲜数据确认。

协议本身不绑定模型家族、参数量、训练方式、processor、backend、数值精度、量化或
reasoning 模式。一次正式运行在生成数据前冻结一个 `candidate_model`、一个
`reference_model`、两者的推理接口，以及两者共享的 generation profile。这样，同一
套实验代码可以检查服务器上不同来源的既有模型，同时仍保留每次运行的身份可审计性。

## 2. 主问题与统计单位

主问题是：在与 candidate 既有数据经过内容和几何等价检查的新场景上，candidate 能否
从按时间排列的 RGB 帧和动作中识别两字段隐藏规则？

主估计量是 fresh-main 上 candidate 的规则 full exact，以 `root_family_id` 为独立
聚类单位计算均值和 bootstrap 区间。每个 root 使用同一地图与动作壳，分别运行
C0、C1、C2、C3；四条 episode 是配对重复测量，不是四个独立样本。

## 3. 推理前必须冻结的对象

以下科学对象由 `config/experiment.json` 固定：

- 896×896、salient renderer、operational 视觉说明；
- `Frame 0 → Action 1 → Frame 1 → … → Action T → Frame T` 的输入顺序；
- rule inference 与 rule-use prompt；
- panel、样本量、数据选择规则、固定分母和指标；
- 规则输出预算 64 tokens、rule-use 输出预算 128 tokens；
- 每题单次 completion，已返回的答案不修复；
- `candidate_model` 与 `reference_model` 共享 generation profile 和可见输入合同。

服务器必须在 runtime 中登记并在数据生成前冻结：

- 两个 condition role 的实际模型身份，至少包括显示名、family/provider、可审计的
  checkpoint/revision 和训练形态；
- 各自视觉预处理、prompt 接入、答案提取、输出预算映射和逐题新上下文管理接口；
- backend 身份、入口和非敏感配置；binding 对完整 backend 声明计算
  `backend_sha256`，响应必须同时记录 `backend_id` 与该哈希；
- 全局 generation profile，包括实际 reasoning 与解码设置；
- candidate 在确认前看过的全部 source data。

`raw_text` 与从中提取的 `answer_text` 都必须保存。不同模型可以有不同的合理答案
提取接口，但不能借此修正文义错误或改变固定评分 schema。confirmation 的结果不能
反过来更换这些对象；若要更换，应登记为新的运行或新协议。

核心传给 backend 的 64/128 是统一的“本请求最大输出预算”数值。各 backend 必须在
`inference_interface` 中说明它如何映射到实际 API（例如是否覆盖 reasoning 与最终
答案的总 completion）；scorer 核对该数值和接口身份，但不假装不同 tokenizer 或服务
具有完全相同的 token 物理含义。因此跨模型准确率可比较，token 效率不能仅凭这里比较。

## 4. 数据设计

所有数量与 seed 只在 `config/experiment.json` 维护。

### 4.1 fresh_main

主测试沿用 `near` layout family 和 `core` action family，只改变具体 root。这样先隔离
“新场景/新历史”，不同时混入过多布局与动作 OOD。每个 root 必须满足：

- C0–C3 使用同一静态地图和同一动作序列；
- 符号轨迹由固定执行器生成；
- 每条历史只与一个规则兼容；
- 中间帧同时给出 mapping 与 response 的可见证据；
- 四条历史最终状态相同，且两扇门都打开；
- 每帧通过 agent、switch 和门状态 renderer audit；
- 四类严格均衡。

筛选前必须索引 candidate 在本次确认前实际使用过的训练、开发、旧评测和模型选择
数据；若结论还声称 reference 同样满足严格新鲜性，则必须索引两者可见数据的并集。
新 root 对 exact layout、D4 旋转/镜像加全局红蓝互换的 geometry orbit、完整
公开历史和单帧 PNG 都不得与 source index 重叠。

runtime 中的 source roots 必须与 index 来源完全一致，并提供可信 receipt，或由执行者
明确确认这些 roots 穷尽了 candidate 看过的数据。若找不到完整历史数据，运行可作为
探索性结果保留，但不能声称是严格新鲜 confirmation，不能用空索引伪造新鲜性。

参考实现登记 source manifest 的路径、行数和文件哈希，并拒绝静默遗漏嵌套
manifest。旧 schema 可以适配，但必须保持完整覆盖、公开/私有配对和四类重叠语义。
source completeness 最终仍包含人工 provenance 声明；代码无法自行证明未提供的数据。

### 4.2 visual_ood

从 fresh-main 事先确定的 root 子集派生。它保持符号状态、动作、物体几何和语义色，
只替换登记过的中性色；每帧重新渲染并审计。它与主图逐 episode 配对，只测试一个
明确的小视觉 nuisance shift，不代表广义视觉泛化。

### 4.3 final_frame_only

只提供主历史最后一帧，动作列表为空。由于同 root 的 C0–C3 最终状态完全相同，末帧
不含区分规则的证据。它测静态捷径与输出先验，不预设结果必须等于随机基线。

### 4.4 empty_visual_evidence

只提供统一中性空白图，动作为空，仍走同一多模态输入路径。它测默认输出分布，不是
一个需要“答对”的能力任务。

### 4.5 matched-history 诊断

直接利用同 root 的合法 C0–C3 配对：C0–C2、C1–C3 只在 mapping 字段不同；
C0–C1、C2–C3 只在 response 字段不同。报告预测是否随真正变化的中间视觉证据
改变，以及配对是否同时答对。它避免把因果已破坏的伪历史当成有唯一标签的分类题。

## 5. 两个 condition role

四个规则识别 panel 都运行：

- `candidate_model`：本次需要确认的预先选择模型；
- `reference_model`：推理前声明的配对参照。

reference 的选择理由和它与 candidate 的关系必须写入 runtime 身份说明。两者接收
相同 prompt、帧、动作、顺序、输出预算和全局 generation profile。各自的 processor
实现与模型身份可以不同，但必须登记，且不能在结果出来后改变。candidate 减 reference
按 episode、root 配对计算；它是相对于已声明参照的差异，不自动代表训练因果效应。

## 6. 规则使用测试

识别正确不等于模型会使用规则。因此 fresh-main 完成后，从事先确定的 root 子集为
每条 episode 构造两个 `INTERACT` probe：agent 位于平衡选择的 switch 上，一次两门
全关，一次两门全开。合起来区分 mapping 与 open-only/toggle。

每个 probe 有五种上下文：正确规则、candidate 在 fresh-main 自己预测的规则、只翻转
mapping、只翻转 response、不提供规则。输入是明确的符号
`world + current state + action + supplied rule`，输出是下一状态 JSON。这里只测试
candidate 是否能使用显式规则，不再测试视觉读取。

分别报告：

- `supplied-rule follow`：输出是否符合当前提供的规则；
- `true-rule utility`：输出是否符合世界真实规则。

故意提供错误规则时，两项本来可能相反。`no_rule` 没有唯一可推出的下一状态，只看
默认行为。主规则预测非法时，`predicted_rule` 保留在分母并计错。rule-use 低分还可能
来自任务或输出 schema 迁移，因此不能单独归因于规则表示不可用。

## 7. 指标与统计

主要结果是 fresh-main candidate full exact 的 root-macro 均值与 95% root-cluster
bootstrap 区间。次要结果包括 parse rate、两个字段准确率、C0–C3 混淆和预测分布、
candidate 减 reference、visual-OOD 减 main、两个无信息控制、matched-history 配对
sensitivity/joint correctness，以及 rule-use 的两类指标。

所有次要区间是描述性的；不把相关 panel 伪装成独立确认检验，也不按 episode 把同一
root 的相关样本当作独立样本。正式运行没有性能硬门。

## 8. 运行、缺失与重试

每道题使用新上下文，不在请求间保留对话或把其他题输出喂回模型。基础设施故障可以
补跑同一固定 request，必须保留失败记录，并确保最终每个 request ID 恰好一行。
已经返回的空文本或非法内容不是基础设施失败，不能为修答案而重试或删除。
参考 runner 每完成一道题就原子持久化，并在恢复时严格验证后跳过已有 request，只补
缺失项。多个 worker 必须写各自的 shard 文件，不能并发覆盖同一输出。

“单次 completion”禁止 best-of-n 和按答案内容重试。若进程在远端已经返回、但本地
行尚未落盘的窗口崩溃，严格恢复需要 backend 以 `request_id` 幂等，或用已登记 seed
确定性重放；否则必须报告该 shard 的恢复事实，不能把潜在第二次随机采样写成严格
单调用证据。模型权重可只加载一次，但每次 `generate` 必须清空请求级对话/KV 状态，
并在 `request_context_management` 中记录实际做法。

服务器可以自由选择设备、batch、并行、调度器、容器、cache、兼容依赖和计算 kernel。
若替换参考 runner，必须保持所有帧按原顺序进入实际接口，现场从图片字节和动作重算
输入指纹，并保存 raw response、condition identity 与 profile identity。

参考 runner 是执行信任边界：scorer 可以验证登记的哈希与 schema，但不能从响应行
反向证明自定义 backend 确实调用了所声明模型。数据选择也必须在任何推理前保存
selection manifest，并从 candidate 0 开始按固定规则接受最早合格候选，不能看到
结果后跳过题目。

## 9. 多模型运行与独立性

当前 binding/scorer 一次只处理一组 candidate/reference；两者可以是任意实际模型。
每个 candidate 必须用其自身历史可见数据建立 source index，因此换模型应新建 binding，
不改科学代码。若多个 candidate 要做严格 N 模型横向比较，需要在当前 pair 协议之外
增加 suite manifest：推理前共同声明全部对象，以其 source roots 并集只生成一套 fixed
requests，并把每个 pair binding 绑定到该 suite。否则可以分别运行并描述，但不能把
若干独立 pair run 写成一个已受当前 scorer 直接支持的严格 N 模型配对结果。

一旦 confirmation 结果用于选择模型、checkpoint、prompt、processor 或 generation
profile，这批题对被选对象就不再独立。可以报告探索性选择结果，但最终确认必须使用
另一批从未参与选择的新鲜数据。

## 10. 有效性停止条件

低准确率、类别偏置或 OOD 下降都不是停止理由。只有下列情况使正式证据无效并要求
修复后重跑：source freshness 无法证明；题目不可解或 renderer/执行器不一致；公开
输入泄漏标签；请求分母或配对身份改变；runtime 身份与预数据绑定不同；推理因故障
缺失；scorer 自检失败。

## 11. 结论边界

若 fresh-main 高、优于 reference、预测依赖中间帧、视觉小扰动稳定且 rule-use 能
跟随 supplied rule，可以说：该 candidate 加上“先输出固定 DSL，再显式把 DSL 喂回”
的两次调用管线，在本 Switch-Door DSL 内产生了可泛化、可被第二次调用使用的规则
artifact。它不单独证明一次前向内部使用同一表征。

即使全部成立，也不直接证明 JEPA 必须加入、开放式代码生成、长程规划或已经解决
ARC-AGI-3。本实验只验证“动态 RGB 历史 → 固定 DSL 规则 → 一步规则使用”这条最小
链路，为后续是否接入 learned latent、扩大规则空间或进入 rollout 提供依据。
