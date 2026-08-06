# SwitchDoor 规则到下一状态 LoRA 实验协议

## 1. 定位与唯一问题

本实验补齐项目主线中独立的第二个训练方向：

```text
显式规则 + 当前状态 + 动作 → 下一状态
```

唯一研究问题是：在保持 Qwen3.5-9B、prompt、输入、解码和确认面板不变时，
一个小规模方向 B LoRA 是否改善模型对显式 SwitchDoor 规则的因果遵循？

它不测试从视觉或 history 发现规则。system prompt 已公开 DSL 语义，因此正结果只
能说明模型更可靠地执行给定规则。

机器可读的数字、seed、模型身份和训练配方以 `config/experiment.json` 为唯一事实源。
该配置与 `prompts/apply_rule.txt` 共同绑定为一个 v1 scientific-contract digest；改动任一
科学项或 prompt 都应建立新协议，不能仍冒充本实验。

## 2. 条件和唯一变化

主比较包含：

- `frozen_base`：注册的 Qwen3.5-9B，不加载 adapter；
- 三个 `rule_use_lora`：同一基座分别使用三个注册训练 seed 得到的方向 B LoRA。

两边必须使用逐字相同的 messages、thinking-on generation profile、request seed、
输出合同和固定分母。唯一允许改变模型行为的实验因素是方向 B LoRA。

本轮不含 RGB、JEPA、动态 history、predicted rule、`supplied_rule=null`、MOVE、
planner、在线修订、联合训练或 EM。

## 3. 模型看到的输入与输出

模型只看到固定 system prompt，以及：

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

输出必须是唯一一个严格 JSON：

```json
{"red":"open","blue":"closed"}
```

额外解释、Markdown、非法值、重复键、空答案和截断答案均计错。target、split 名、
context、root/sample ID 和 scorer 字段不得进入 messages。

## 4. 完整语义空间与划分

完整非空输入空间是：

```text
2 个 switch × 4 种门状态 × 4 条规则 = 32 个唯一 semantic cells
```

去重键是完整的 `state + action + supplied_rule`。J4B 的 root、sample、context 和
decode seed 不是新语义，不能用来拆训练集。

门状态用 `1=open, 0=closed` 表示。划分为：

| split | door pattern | unique cells | 角色 |
|---|---|---:|---|
| development train | `10/01` | 12 | 单一 recipe 的开发训练 |
| development holdout | `10/01` | 4 | 只选 epoch |
| final train | `10/01` | 16 | 选完 epoch 后，三个 seed 从头训练 |
| confirmation | `00/11` | 16 | 最终 frozen-vs-LoRA 比较 |

四个 development holdout cell 在配置中事前固定。Confirmation 继承 J4B 的
`both_closed/both_open` endpoint；研究者已经看过这一题型，所以它不是完全盲的新任务，
但它与 train/dev 的模型可见输入严格无重叠。

所有 target 由 scorer 和数据审计器根据公开 `state + supplied_rule` 调用固定 executor
现场重算。不得使用隐藏 true-world rule 生成训练目标。

## 5. 训练

只使用一套 LoRA recipe，不扫 rank 或 learning rate：

- language-backbone linear modules 上的 LoRA，rank 16、alpha 32、dropout 0.05；
- BF16、非量化；视觉模块、connector、embedding、lm head 和其余参数冻结；
- AdamW，学习率 `5e-5`，cosine schedule，5% warmup，global effective batch 4；
- 不 packing、不截断；loss 只覆盖最终 assistant JSON token；
- 不添加人工 chain-of-thought。

服务器必须先审计 language-backbone prefix，并显式提供、随后记录它下面的全部 eligible
`nn.Linear` module 名称；不能任选子集，这些名称也不能属于视觉侧。具体模型加载 API、
micro-batch、梯度
累积、多卡拓扑和 attention 实现可适配，但不得改变全局 batch 和上述科学配方。

开发阶段从同一基座、使用同一个 tuning seed，分别独立训练 10、20、40 epoch；每个 run
的 cosine scheduler horizon 就是该候选 epoch，避免选择轨迹与最终重训轨迹不一致。每个 adapter
在四个 development holdout cell、三个固定 decode seed 上评估，依次按 strict exact、
exact given parsed、parse rate 和更早 epoch 选择。Confirmation 不得参与选择。

选定 epoch 后，将 12 个 development train 与 4 个 development holdout 合并为 16 个
final-train cells，用三个新 seed 从相同基座重新训练。重复 epoch 是 optimization exposure，
不能写成新增独立样本。

## 6. Confirmation 的因果配对

16 个 confirmation cells 构成八条无方向重复的 edge：

- 四条 mapping edge：在 `00` 上保持 response 不变，只翻转
  `same_color ↔ cross_color`；
- 四条 response edge：在 `11` 上保持 mapping 不变，只翻转
  `open_only ↔ toggle`。

一条 edge 只有在两端都严格预测正确、且输出按规则产生预期变化时才通过。恒定输出、
忽略 supplied rule 或只会一个规则字段都不能通过主指标。

每个模型状态运行 16 cells × 3 decode seeds = 48 requests。主确认共 192 requests；
另有开发 checkpoint 的 36 requests 和 seen-state 诊断的 64 requests，总注册生成预算为
292。低分或模型恒猜不减少请求数，也不触发性能门。

Seen-state 诊断要求 frozen 与三个 LoRA 各运行 16 个 final-train states；它只帮助区分训练
状态记忆和 confirmation 状态组合泛化，不参与 checkpoint 选择或主指标。

## 7. 指标和统计口径

唯一主指标是：

```text
unique_edge_macro_causal_rule_use_exact
```

主对比是三个 LoRA 训练 seed 的主指标均值减去 concurrent frozen base。辅助报告：

- 16 cells 逐项 exact；
- mapping-edge 与 response-edge exact；
- parse、truncation 和 exact given parsed；
- frozen/LoRA 配对 discordance；
- 每个训练 seed 和 decode seed 的完整结果；
- seen-state 诊断。

这是穷举的有限 16-cell panel。训练 seed 和 decode seed 是稳定性重复，不是新增题型；
不复制成假 root，也不报告会暗示广泛任务总体的 bootstrap 置信区间。

## 8. 解释规则

- Base 与 LoRA 都满分：方向 B 在当前固定 DSL 上已由基座解决，不继续扩大这项训练；
- LoRA 三个 seed 稳定提高 edge 和 cell 语义准确率：支持小 SFT 改善显式规则使用；
- strict exact 只随 parse 上升：结论限于输出合同改善；
- seen 高而 confirmation 低：说明记住 mixed states，未形成状态组合泛化；
- LoRA 不稳定或退化：保留裸模型作为下一闭环组件，并完整报告负结果。

任何结果都不能证明未知规则发现、JEPA 优势、视觉理解、长程世界模型、规划、EM 或
ARC-AGI-3 已解决。

## 9. 有效性与环境适配

只有会破坏问题本身的情况 fail closed：split 重叠、冲突标签、答案泄漏、错误模型或
adapter、两条件 prompt/seed/分母不同、confirmation 参与选择、非有限训练、缺失基础设施
响应未补齐、scorer 未按 executor 现场重算等。完整列表以配置为准。

正式 scorer 还会绑定 canonical request 文件、response 文件、training seed、selected epoch、
adapter metadata，并拒绝 mock artifact；这用于防止子集报告、错 adapter 和烟雾测试被误当成
正式结果。Adapter 权重还以轻量 digest 绑定：同一 seed 的 confirmation/seen 必须相同，
三个 final training seed 不得解析为同一份权重。

最终评分还必须带回 development requests 与三个候选 responses，scorer 会现场重算 selection
并与 `selection.json` 精确核对。由于 confirmation 题型与 executor 已经公开，这不能证明人类
意义上的盲测时间顺序；它能保证正式 artifact 没有用手写的选择结果替代 dev 证据。执行过程
仍须遵守“先冻结 selection，再查看 confirmation 分数”的纪律并在报告中记录。

逐 cell 的三个 decode seed 正确数、失败 seed、state 和 supplied rule 写入独立的
`*_scored_cells.jsonl`，使整体分数可以追溯到具体失败规则，而不把明细堆进主报告。

服务器 Agent 可调整 CUDA/依赖、加载 API、GPU 数量和拓扑、sharding、batch 实现、
cache、路径、容器、调度器和日志。若必须改变科学项，应记录为新协议或明确偏差，不能
静默沿用本实验名称。
