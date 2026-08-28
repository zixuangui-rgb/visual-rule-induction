# J4C 实验协议：固定模型下的证据接口配对诊断

## 1. 背景与目标

J4A 检查结构化 evidence 能否被 LLM 转成两字段规则。其 thinking-on 结果在能解析的
子集中表现很强，但旧 2112-token combined cap 出现约一半且依路径不同的截断，因此旧
completion 不能用于公平的跨路径比较。用户提供、但未随本包附带的 J4B 服务器报告显示，
显式 supplied rule 会改变同一裸模型的一步门状态预测；这为规则使用提供了先验诊断，
但不是本包自行验证的结果，也不是执行 J4C 的前提。

J4C 因而只回答一个问题：

> 在相同题目、相同裸模型、相同 generation profile 和相同输出合同下，完整 predictive
> structured interface 是否比直接 RGB 更容易让模型恢复隐藏规则？

本轮不训练模型，不引入 LoRA，也不测试长程规划。

## 2. 实验设计

### 2.1 配对条件

每道题同时构造四条路径：

| 路径 | 模型收到的信息 | 作用 |
|---|---|---|
| `direct_rgb_public_input` | H0/H1/H2 support 与 rule-neutral Q0，共4张896×896 RGB | 直接视觉基线 |
| `structured_observed_support` | 三个冻结 probe 从 observed V-JEPA latent 解码的 support 轨迹 | 状态读取诊断 |
| `structured_predicted_query` | 三 predictor × 三 probe 形成的9条 query 预测轨迹 | 主要 predictive interface |
| `privileged_oracle_query_reference` | 三条真实 query 状态轨迹 | 特权语言侧参考 |

四路保留各自自然信息预算：4张图、3条、9条和3条记录。probe 具有监督，语义对象也不
完全相同，因此路径差异只能称完整接口效用，不能称 encoder-only JEPA 因果效应。

### 2.2 数据与独立单位

本轮复用 J4A 的 `upstream_confirmation_v3` 子集：64 roots，每个 root 含 C0–C3 四题，
共256题、四类各64题。四路径展开为1024次请求。

这些数据已经用于 J4A，而且模型工作点是在看到 J4A/J4B 后冻结的，所以本轮永久标记为
`paired_post_result_diagnostic_reused_from_j4a`。它不是 fresh confirmation，也不支持
新的泛化声明。

统计独立单位是64个 `root_id`。同一 root 内的四规则与四路径都是重复测量；不能把
256题或1024次请求当作独立样本。

### 2.3 固定模型与生成工作点

模型固定为 `config/experiment.json` 中与 J4A/J4B 相同的裸 Qwen3.5-9B revision：

- adapter 为 null；
- 不做新训练；
- BF16、无量化；
- direct RGB 使用该模型 revision 的默认视觉预处理，不覆盖 resize 或 pixel budget；
- 四路使用绑定 revision 的默认 chat template，不改角色包装或追加提示；
- thinking-on、单次 completion、fresh context；
- 四路共享采样参数和 8192-token combined generation cap；
- 同一 sample 的四路共享由 sample 身份确定的 seed；
- 不做 best-of、工具调用、检索或答案内容重试。

8192 是在已知旧 2112 工作点产生严重截断后，为本次诊断事前冻结的新上限。它不是能力
阈值，也不保证零截断。`truncated` 的冻结定义是生成 token 数达到8192；响应中的 token
数和标记不一致会使运行无效。正式运行中的截断仍计错，不能只重跑截断题。

旧 J4A completion 与本轮 generation profile 不同，明确禁止复用。J4B 只作为规则使用
机制的先验诊断；若未来要报告完全统一工作点的 J4A→J4B→J4C 链路，应在 J4C 工作点下
重跑 J4B，而不是直接拼接旧分数。

## 3. 模型输入与隔离

`data/public/aligned_samples.jsonl` 是构造 catalog，不是 prompt。`build-panel` 为每个
sample/path 生成一个公开 opaque request，并另存私有 request index。

模型实际只能收到：

- `system_text`；
- `user_text`；
- direct 路径的4张有序图片二进制，或单一路径的匿名结构化 readings。

以下内容不能成为模型文字 token：path 名、sample/root/request ID、provenance、标签、
其他三路 payload、frame ID、文件路径和 SHA-256。图片路径与哈希只能由 runner 用于加载
和核验二进制资产。

`data/scorer_only/labels.jsonl` 只由 scorer 读取。响应只返回 opaque request ID；scorer
通过私有 index 恢复 sample/root/path，再连接 gold。

## 4. 输出和推理合同

最终答案必须严格为一个且只有一个两字段 JSON：

```json
{"switch_mapping":"same_color","door_response":"toggle"}
```

允许值完整定义在机器配置中。不接受解释文字、额外 key、重复 key 或语义修复。thinking
输出只按冻结规则提取最后一个 `</think>` 后的后缀；没有 marker 时保留完整 decoded
suffix，不搜索其中的局部 JSON。

模型已经返回的空白、非法或截断答案计错并留在固定分母中。基础设施错误不是模型答案，
应补齐同一个冻结 request 后再评分；不得换题、换 seed、换 prompt 或只重跑错题。

## 5. 指标与分析

唯一主指标：`root_macro_full_rule_exact`。

唯一主比较：

```text
structured_predicted_query - direct_rgb_public_input
```

每个 root 内先对 C0–C3 求均值，再跨 root 计算均值与 root-cluster bootstrap 区间。

固定的次要诊断为：

- observed − direct；
- predicted − observed；
- oracle − predicted。

这些次要差值只用于定位完整接口的差异。由于记录数、噪声和语义对象不完全相同，它们也
不能解释为 predictor、probe 或 encoder 的单一因果效应；oracle 也不是保证数值最高的
统计上限，LLM 仍可能在理解或生成环节失败。

同时报告字段准确率、parse rate、truncation rate、exact-given-parsed、C0–C3混淆、预测
分布，以及各路径图片数、输出 token、可得的输入 token 与延迟。输入 token 或延迟若后端
确实无法提供，可记为 null 并报告 coverage；它们不改变主分数。不同后端的延迟口径不能
直接比较。conditional 指标只解释失败来源，不能替代全分母主指标。

## 6. 有效性边界

以下情况使运行无效：数据或路径错配、模型身份不同、四路 generation profile 不同、
标签/内部身份进入模型文字、图片未完整进入 processor、请求或响应缺失/重复、基础设施
错误未补齐、评分分母改变、mock 混入正式响应。

以下情况都是有效结果而不是停止理由：分数低、恒猜、类别偏置、路径无差异、oracle 不高、
仍有截断或解析失败。本轮 `performance_gate=null`，1024个冻结请求必须完整处理。

服务器可以适配依赖、加载 API、GPU 数与拓扑、并行、batch、缓存、容器、调度器和绝对
路径。只要模型可见输入、模型状态、生成合同、固定分母和评分语义不变，就不构成协议偏差。

## 7. 结论边界

J4C 可以回答哪条完整证据接口在当前合成 SwitchDoor DSL 上更容易被同一裸模型使用。
它不能证明原始 JEPA latent 优于 RGB、开放程序综合、长程世界模型、ARC-AGI-3 已解决，
也不能把本诊断池结果包装为 fresh 泛化证据。
