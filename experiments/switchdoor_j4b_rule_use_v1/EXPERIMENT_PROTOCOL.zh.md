# J4B 实验协议：显式 DSL 对 LLM 一步后果预测的因果控制

## 1. 定位与唯一研究问题

项目主线要求从动态 history 得到可保存的显式规则，再让规则影响后续预测。J4A
测试第一段：裸模型能否从前序 JEPA 管线产生的 answer-free 结构化证据中输出两字段
规则。J4A 的 fixed executor 会运行该 artifact，但这只验证规则的外部执行语义，并不
说明 LLM 自己会使用它。

J4B 只测试第二段：

> 固定与 J4A 相同的裸模型状态，向模型显式提供 SwitchDoor 两字段 DSL 后，仅改变
> supplied rule，模型对同一状态和 `INTERACT` 的下一门状态预测是否按照规则改变？

这是一次配对的规则干预实验，不是新的规则识别基线。

## 2. 本轮明确不做什么

本轮没有图片、JEPA latent、动态 history 或坐标定位；不训练或加载 LoRA；不扩充
规则族；不测试 MOVE、长程 rollout、planner、在线规则修订或 EM。输入直接说明
agent 位于哪种颜色的开关上，避免把空间读取能力混进规则使用结果。

## 3. 模型与 J4A 来源

模型身份、revision、adapter 状态、数值精度与量化状态由
`config/experiment.json` 唯一维护。正式 J4B 使用与 J4A 主运行相同的裸模型，所有
条件共用同一 thinking-on generation profile；本轮不再加入 thinking-off 面板。

`predicted_rule` 只能来自 J4A 正式评分记录中的
`thinking_on / predicted_query`。面板生成器同时读取 J4A 的 `report.json`，核对模型
状态和主条件。它不读取 J4A 的准确率来选择 root，也不把无效预测替换为 oracle。

包内 source subset 在 J4A 结果产生前，已经从 J4A 的 64 个 root 中按注册 salt 的
哈希顺序固定选出 16 个完整 root。每个 root 保留 C0–C3 四条规则，因此 root 是
独立统计单位，四规则、两类 probe 和五种 context 都是 root 内配对重复。

## 4. 配对实验设计

每条 source sample 使用同一个事前分配的红或蓝开关。16 个 root 中红、蓝开关各
8 个，分配不读取规则或模型结果。

每条 sample 有两个 probe：

1. `mapping_both_closed`：两门都关闭。在相同 response 下翻转 mapping，受影响的门
   必然不同；
2. `response_both_open`：两门都打开。在相同 mapping 下翻转 response，目标门必然
   出现“保持打开”与“关闭”的差异。

每个 probe 与五种 supplied-rule context 完全交叉：

- `oracle_rule`：提供真实规则；
- `predicted_rule`：提供 J4A 实际输出的规则；若 J4A 输出无效，则公开输入为 null，
  但该 sample 仍保留在全链路分母；
- `flip_mapping_rule`：只翻转真实规则的 mapping；
- `flip_response_rule`：只翻转真实规则的 response；
- `no_rule`：不提供规则，仅观察模型默认输出。

正式分母由配置固定为 16 roots × 4 rules × 2 probes × 5 contexts = 640 requests。
同一 sample/probe 的五种 context 使用同一配对 seed；请求顺序由固定 salt 打散。每题
使用全新会话、单次 completion，不跨题传递 KV state。

640 是固定的**带 seed 请求数**，不是 640 种不同语义题面。因为状态只含开关颜色、
两种门初态和四条规则或 null，模型可见内容共有 20 种规范组合；它们在不同 J4A
sample、context 角色和配对 seed 下重复，用于测量随机解码下的规则遵循可靠性，并与
J4A 的 64 条规则预测逐样本连接。因而 bootstrap 区间只描述这 16 个冻结 root/seed
cluster 下的可靠性，不代表对未见规则族或更丰富状态的泛化区间。

## 5. 模型真正看到什么

模型只收到固定 system prompt 和以下三项：

```json
{
  "state": {
    "agent_on_switch": "red",
    "doors_before": {"red": "closed", "blue": "closed"}
  },
  "action": "INTERACT",
  "supplied_rule": {
    "switch_mapping": "same_color",
    "door_response": "open_only"
  }
}
```

system prompt 公开 DSL 的通用含义，但不告诉模型某道题的 context 名称、真实规则或
正确后果。`root_id`、`sample_id`、`oracle/flip/predicted` 标签、J4A 正确性和 scorer
字段均不进入 messages。公开 request 使用不携带语义的 opaque ID。

模型输出只有下一步两扇门：

```json
{"red":"open","blue":"closed"}
```

scorer 只接受恰好两个键和合法值。额外解释、Markdown fence、重复键、近义词、非法
JSON、空答案与截断答案全部计错，不做语义修复。

正式响应必须保留完整解码的 `raw_text`；`answer_text` 只能是协议规定的 thinking
后缀提取，scorer 会核对二者，不能用后处理后的正确 JSON 替换原始模型答案。

## 6. 为什么干预可以回答研究问题

单独在 `oracle_rule` 上答对不够，因为模型可能依赖一个固定默认规律。J4B 的核心比较
保持模型、prompt、状态、动作和解码 profile 不变，只改变 supplied rule：

```text
两门全关：oracle_rule ↔ flip_mapping_rule
两门全开：oracle_rule ↔ flip_response_rule
```

固定 executor 已验证每个注册 pair 的两个正确后果都不同。因此，只有模型在 pair 两边
都符合各自 supplied rule，而且输出随规则发生预期变化，才算具有这项规则使用能力。

## 7. 指标与统计单位

唯一主指标是 `root_macro_causal_rule_use_exact`。

对每条 source sample：

1. mapping probe 的 oracle 与 flip-mapping 都必须符合各自 supplied rule，且两边输出
   不同；
2. response probe 的 oracle 与 flip-response 都必须符合各自 supplied rule，且两边
   输出不同；
3. 两项同时满足时，该 sample 的 `causal_rule_use_exact=1`。

先在每个 root 内对四规则求平均，再跨 16 个 root 求均值；以 root 为 cluster 给出描述性
bootstrap 区间。请求、probe 和同 root 的四规则不能被当作独立样本。

同时报告：

- mapping 与 response 单独的 intervention exact；
- oracle 两 probe joint exact；
- 每个 context 的 parse rate、supplied-rule follow 和 true-world utility；
- J4A predicted rule 的 valid rate 与 exact rate；
- `application_given_valid`：只在 J4A 提供合法 DSL 时，J4B 是否忠实执行该 DSL；
- `full_chain_exact`：J4A 规则正确且 J4B 在两个 predicted-rule probe 上均预测真实后果；
- `no_rule` 输出分布及其与真实世界的一致率，但后者只描述默认行为，不称为普通准确率。

故意错误规则下，supplied-rule follow 与 true-world utility 可能方向相反；前者高、后者
低是模型忠实执行错误 supplied rule 的预期结果，而不是矛盾。

## 8. 无效 J4A 输出、缺失与重试

J4A 输出非法时必须区分两个分母：

- 全样本两段链路指标：该 sample 保留并计为链路失败；
- 条件应用指标：只在确实存在合法 predicted DSL 的 sample 上计算，并明确报告条件分母。

不能像旧实现那样用一个 `continue` 同时模糊两种含义。

已经返回的非法、空白或截断模型答案计错，不能按内容重试或移出分母。下载失败、进程
中断或服务错误属于基础设施问题，可以恢复同一个固定 request；正式评分前必须补齐全部
固定 request。准确率低、恒猜、忽略 supplied rule 或 no-rule 表现异常都是实验结果，
不是自动停止后续请求的理由。协议没有性能 hard gate。

## 9. 服务器可适配的工程层

服务器 Agent 可以根据真实环境选择模型加载 API、依赖版本、GPU 数量与拓扑、batch、
sharding、cache、容器、调度器和 attention kernel，也可以替换顺序 HF 参考 runner。

适配后必须保持：同一注册模型状态、相同 messages、五条件统一 generation profile、每题
新上下文、单次 completion、固定 request identity、无答案内容重试和固定评分分母。
若 backend 不支持配对 seed，应记录这一限制；scorer 会报告额外解码噪声，而不是因机器
环境不同自动停止实验。

## 10. 结果解释与下一步

- J4A 高、J4B 高：当前四规则任务的最小 `evidence → rule → consequence` 两次调用
  闭环成立；下一步做匹配的 RGB 与 JEPA evidence 归因，而不是继续扩大裸测；
- J4A 低、J4B 高：规则应用不是瓶颈，后续训练应集中在 `evidence → rule`；
- J4A 高、J4B 低：优先训练 `rule + state + action → next state`；
- 两者都低：两个方向分开训练，不能用一次混合 LoRA 掩盖失败位置。

正结果最多支持：相同裸模型能在当前固定四规则 SwitchDoor 中使用显式两字段 DSL，
让该规则因果控制一步 `INTERACT` 门状态预测。若 full-chain 也高，才支持当前任务内的
最小两次调用闭环。

它不证明模型单次前向内部使用了同一 latent 规则表征，也不证明 JEPA 优于 RGB、视觉
理解、开放程序综合、长程规划、在线修订、EM 或 ARC-AGI-3 已解决。
