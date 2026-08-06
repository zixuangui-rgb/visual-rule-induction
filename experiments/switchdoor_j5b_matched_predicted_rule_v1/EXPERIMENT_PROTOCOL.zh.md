# J5B 实验协议

## 1. 研究背景与问题

此前实验已经分别验证了结构化状态读取、短程 latent dynamics、结构化 evidence 到规则，以及规则到固定执行器的接口。J5B 不再重复 RGB 基线或 LoRA，而是隔离下一项关键误差：当真实 query observation 被 action-conditioned latent prediction 取代后，规则恢复能力损失多少。

唯一研究问题由 `config/experiment.json` 冻结：在 fresh、配对的 SwitchDoor roots 上，`predicted_query_matched` 相对 `observed_query_matched` 的 root-macro 两字段规则 exact 差值是多少。

## 2. 实验单位与数据

独立统计单位是 root，而不是单条 Qwen request。每个 root 派生 C0–C3 四道配对题，四题共享相同 Q0 与几何结构；不同 hidden rule 只改变支持历史和 query 的后继状态。support 与 query 均执行两次 `INTERACT`。

- development：8 roots、32 样本、64 requests，仅用于工程联调；
- confirmation：64 roots、256 样本、512 requests，用于正式结论；
- 每个 split 内 C0–C3 严格均衡；
- 与 prior registry、另一个 split 和其他 root 禁止语义轨道重叠；
- PNG 精确字节重叠也禁止；
- gold rule 能完成两个注册任务；mapping-only flip 会破坏空间目标，response-only flip 则必定破坏下文定义的确定性功能投影。

只有不可解、渲染/状态不一致、freshness 冲突或配对结构破坏可导致重采样。不能因 predictor、probe、decoder 或 Qwen 表现不好而筛题。

## 3. 冻结前端与两条件

冻结前端由一个 V-JEPA encoder、三个 predictor 和三个 probe 构成。predictor 与 probe 按 seed 升序事前固定为三个对角配对：

| pair | predictor seed | probe seed |
|---:|---:|---:|
| 0 | 2026073101 | 2026072901 |
| 1 | 2026073102 | 2026072902 |
| 2 | 2026073103 | 2026072903 |

`predicted_query_matched` 只使用 H0/H1/H2、对应动作和 Q0，预测 Q1/Q2；`observed_query_matched` 使用真实 Q0/Q1/Q2。两边都由对应 probe 解码为三条匿名 observer records，匿名顺序只由共享 Q0 hash 决定。两条件的模型输入 schema、三条记录、轨迹长度、prompt、Qwen revision、generation profile 和 sample 内 request seed 相同。

这个设计匹配接口形状，不声称两边独立信息量相同。observed 使用真实未来 observation，是 privileged reference。

## 4. LLM 与输出合同

LLM 是冻结的 `Qwen/Qwen3.5-9B` 指定 revision，无 adapter、无新训练。每个请求 fresh context、thinking on、单 completion、无基于答案内容的 retry。服务器后端必须应用登记的 per-sample seed；同一样本两条件共用 seed。

唯一合法答案是严格 JSON：

```json
{"switch_mapping":"same_color","door_response":"open_only"}
```

两个 key 必须恰好出现一次，值来自注册枚举；不允许解释文字、语义修复或 fallback。错误互斥地分为：

1. `truncated_output`；
2. `strict_json_invalid`；
3. `strict_json_valid_semantic_wrong`；
4. `strict_json_valid_semantic_exact`。

基础设施失败不是模型错误，必须修复并补完同一个 request 后才可正式评分；无效、空白、截断或语义错误的模型答案保留在固定分母并计错。

## 5. 指标与统计

主指标是 `root_macro_full_rule_exact`：先在每个 root 内分别对 C0–C3 求平均，再跨 64 roots 求平均。唯一主比较是：

```text
predicted_query_matched_minus_observed_query_matched
```

先计算每个 root 的两条件差值，再对 64 个 paired root differences 做 5,000 次 bootstrap。不能把 512 requests 当独立样本，也不能分别 bootstrap 两臂后再相减。负值表示 predictor insertion loss；95% CI 跨 0 表示当前证据不确定，不能写成等价或非劣。

次要结果包括两个字段 exact、严格解析率、截断率、合法输出中的 exact、预测分布、混淆矩阵、两条件 low-level warning 分布、输入字符/token 数、paired discordance、固定 decoder exact 与 decoder×LLM 错误分解。

## 6. 不增加 Qwen 请求的控制

- gold rule 交给固定 BFS 时全部成功；
- mapping flip 会使空间目标失败；response flip 的一个方向会使目标失败，另一个方向可能仍到达目标但使用不同于 gold-rule shortest 的动作数；两者都必须破坏注册的确定性投影；
- 均衡数据上恒猜 C0 严格为 25%；
- predicted 与 observed 都经过同一个事前固定 DSL decoder；
- 完整 3×3 predictor/probe 组合只做 fixed-decoder 敏感性诊断，不用于选优；
- 移除支持历史后，同 root C0–C3 的模型可见 predicted evidence 必须 canonical byte-identical；
- 把 query action 改为 MOVE_UP 的 latent 结果仅作 predictor action-sensitivity 诊断；固定两次 INTERACT 的主实验本身不能证明一般 action token 使用；
- 两个注册任务上，固定 BFS 的投影逐样本必须与 full-rule exact 一致。投影成功被注册为“目标达成、无执行错误、且动作数等于 gold-rule shortest”；它含 oracle gold-length 评分，不是普通环境成功率。

控制代码执行失败、数据泄漏、身份错配或分母变化会使实验无效；控制准确率低属于要报告的科学结果，不是性能停止门。

## 7. 允许与不允许的改动

不可静默改变：数据 split/seed、两条件定义、Q0 与动作配对、三个 predictor/probe 身份及配对、encoder 身份、prompt、Qwen revision、完整 generation profile、输出解析、固定分母、主指标和 paired-root bootstrap。必须改变时，应记录为协议偏差或新实验。

可由服务器自主适配：兼容依赖、CUDA、GPU 数量与拓扑、batch、并行/sharding、attention backend、模型服务框架、绝对路径、cache、容器、scheduler、日志和 transport。适配后须保留科学输入输出语义并记录实际环境。

`performance_gate` 明确为 `null`。低分、恒猜、predicted 低于 observed、类别不均或 CI 跨 0 都不能中止约定的完整流程。

## 8. 结论边界

J5B 最多估计：在一批 fresh paired roots 上，一个冻结三成员 predictor→probe 接口在固定双 `INTERACT` 查询下，相对真实 query observation reference 的完整规则恢复插入损失。

它不能单独支持 JEPA-vs-RGB 因果结论、encoder-only 效果、一般 action conditioning、learned planning、端到端视觉控制、未知 DSL 发现、开放程序综合、EM 训练或 ARC-AGI-3 竞赛能力。固定 BFS 使用 oracle gold shortest length，使投影在此固定 DSL 上与两字段 exact 对齐；它既不是普通环境任务成功率，也不是学习出来的规划器。
