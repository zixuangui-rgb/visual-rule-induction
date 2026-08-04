# J4A 实验协议：裸 Qwen3.5-9B 从结构化动态证据归纳规则

## 1. 背景与定位

项目主线是让系统从动态 RGB 观察中提取可预测的世界状态，再把状态变化概括为可执行
规则，最终用于交互决策。J0.5–J3 已经完成状态可读性、动作条件动力学、证据生成和固定
DSL compatibility 验证。与此同时，独立的 RGB 基线已经验证训练后视觉模型可直接识别
当前四规则任务。

J4A 现在只补中间缺口：一个未经本项目训练的 LLM 是否能读懂前序 JEPA 管线给出的
answer-free 结构化证据。它不是 JEPA 与 RGB 的优劣比较，也不是训练实验。

## 2. 研究问题与假设

唯一主问题是：固定裸 `Qwen/Qwen3.5-9B` 在完整 `predicted_query` 上能否输出正确的
两字段规则。

三个诊断问题是：

1. 若给无视觉与动力学误差的 `oracle_query`，语言侧参考表现是多少；
2. `observed_support` 与 `predicted_query` 的差异是否提示应优先检查上游结构化接口；
3. 删除 t0、t1 后，结果是否下降，说明模型实际利用了状态变化历史。

此前 thinking-off 在另一个 oracle-symbolic 接口上出现过塌缩，因此它不再作为能力主
工作点。主实验使用 Qwen 原生 thinking；另在事前固定的小子集上保留 thinking-off，
只诊断运行模式依赖，不参与选择。

## 3. 实验对象

唯一模型是配置中绑定的 `Qwen/Qwen3.5-9B` revision。禁止加载 adapter、既有视觉
LoRA 或结构化证据 LoRA，也不从头预训练、继续训练、扫模型或根据本实验结果换
checkpoint。

正式主运行固定 BF16、无权重量化。加载 API、batch、设备拓扑、attention kernel、
cache 与路径由服务器适配并记录；本包不以特定 CUDA、单卡或目录作为科学启动条件。
若另跑量化版本，应登记为探索性附加条件，不能替代主运行。

## 4. 数据与配对设计

数据来自 `switchdoor-prellm-evidence-bridge-v1` 中在方法冻结后生成的
`upstream_confirmation_v3`。它先前只用于固定算法和上游证据评价；本轮把它作为 J4A
接口诊断集，不冒充为一次全新生成的独立 confirmation。

从全部 source roots 中，只按配置的 `SHA-256(salt, root_id)` 顺序取固定子集；选择
不读取规则标签、fixed solver 结果或 LLM 结果。每个 root 同时保留 C0–C3，root 是统计
独立单位，四道题是配对重复。

三个全量条件是：

- `predicted_query`：3 个冻结 predictor 与 3 个冻结 state probe 产生的九份读数；
- `oracle_query`：真实 query 状态，作为无视觉/动力学误差的语言侧参考；
- `observed_support`：对已观察 support 帧的 state probe 读出。

`h2_only` 是从同一道 `predicted_query` 深拷贝后，只把 t0、t1 的 `agent_cell` 与两扇
门状态设为 `null`；scene、动作、成员、warning、t2 和全部其他字段不变。它与上游重新
关闭 history mask 后运行 predictor 的机制性对照不是同一件事，不能混写。

具体 root、任务、条件和请求分母只在 `config/experiment.json` 与由它生成的
`subset_receipt.json` 中维护，代码会验证两者一致。

## 5. 模型输入与输出

模型每题只收到两条 message：固定 system prompt，以及匿名化后的 evidence JSON。
通道名统一改成 `anonymous_low_level_readings`，member ID 重新编号；condition、sample、
root、标签和 probe 均不进入模型上下文。每题使用全新会话/KV 状态，单次 completion，
不使用工具、检索、自一致性投票或答案内容重试。

正式输出只有两个字段：

```json
{"switch_mapping":"same_color|cross_color","door_response":"open_only|toggle"}
```

scorer 只接受恰好两个键和合法值。额外解释、Markdown fence、重复键、近义词、非法
JSON、空答案或截断答案全部计错；不做语义修复。缺失响应或基础设施运行错误说明
panel 尚未完成，应补跑同一固定 request，而不是把机器故障记成模型能力错误。

thinking-on 与 thinking-off 使用模型各自的冻结原生工作点，预算和解码不同。因此二者
比较不是纯 thinking 单变量因果效应。thinking-on 采用 Qwen3.5 原生采样参数，并设单一
`max_new_tokens=2112` 总上限；2048 reasoning + 64 answer 只是预算设计意图，HF/API 不
强制分段。同一 profile 内，同一 sample 的不同 evidence 条件共用由 base seed 与 sample
ID 哈希得到的随机 seed，以减少配对差值中的解码噪声；thinking-on/off 仍使用不同 base
seed。本轮不通过多 seed 选择最好结果。

## 6. 指标与统计

主指标是 `thinking_on / predicted_query` 的 root-macro full-rule exact。每个 root 先对
四条规则求均值，再跨 root 求均值，并以 root 为 cluster bootstrap 单位给出描述性 95%
区间。

同时报告 parse rate、mapping/response 分字段准确率、C0–C3 混淆、预测分布、运行错误
与截断数。固定 executor 在每个预测 DSL 上运行八个 private 一步反事实 probe，报告
all-8 exact 和逐 probe 准确率；在当前四规则 DSL 中，它只验证 artifact 的行为语义，
不能包装成独立的“规划能力”。

配对诊断报告 oracle−predicted、observed−predicted、predicted−h2，以及小子集上的
thinking-on−off。oracle/observed 各有三份记录，predicted 有九份，观测角色也不同，
因此差值只用于定位，不是严格的因果误差分解。固定 fractional compatibility solver
作为数据可解性与上游参考，不是被测 LLM。

## 7. 无效条件与运行策略

协议没有性能 hard gate。准确率低、恒猜、类别偏置、h2 不降或 oracle 失败都是需要
解释的结果，不能因此自动停止剩余冻结 panel。

只有会破坏科学问题的事实使运行无效：公开输入泄漏答案；root 不完整或条件错配；h2
改变了未登记字段；实际模型/revision 错误；使用 adapter 或新训练；模型看到 metadata/
scorer；响应缺失、重复或与请求错位；评分分母改变。

服务器可为基础设施故障补跑同一固定 request，并采用 batching、分片、并行、断点保存
或服务 API。已经返回的非法答案不能因内容而重试或删除。所有 raw output、final answer
字段和真实 runtime 均需保存。

## 8. 结论边界与下一步

若 predicted 高，可以说：裸 Qwen3.5-9B 能在当前固定四规则 SwitchDoor 分布中读取由
前序 JEPA 管线派生的低层结构化证据并输出可执行 DSL artifact。oracle/observed/h2 的
相对结果只帮助判断下一步优先排查哪一段接口；不能凭单个差值给某个上游组件作因果
归因。若 oracle 也低，才优先考虑语言接口或少量结构化证据训练。

无论结果如何，本实验都不证明 JEPA 优于直接 RGB、开放程序归纳、长程 rollout、EM
学习或已经解决 ARC-AGI-3。完成 J4A 后，才根据 RGB 基线和本结果设计同 root、预算匹配
的 J4C 表征比较，再决定是否进入更长历史与闭环行动。
