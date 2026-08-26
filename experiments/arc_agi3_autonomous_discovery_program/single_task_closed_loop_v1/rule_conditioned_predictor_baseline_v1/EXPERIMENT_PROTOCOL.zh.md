# J2b/J2h 标准 baseline 现场测量协议 v3

## 1. 研究问题

在各自冻结的 confirmation 数据和 checkpoint 上，现场测量 J2b action-collapsed 单步对照与
J2h history-masked 两步对照的标准 accuracy。本包不训练、选择或修改 checkpoint，也不支持
规划、规则发现或通关能力结论。

## 2. 固定测量定义

### 2.1 J2b 单步

- 条件：`confirmation / query_only`；固定 seed 为
  `2026072971/2026072972/2026072973`，每个 seed 恰好 128 roots；
- 干预：四个 MOVE 查询均使用同一个 collapsed action token，其他输入保持源协议不变；
- 推理：真实加载匹配的冻结 checkpoint，对四个分支产生预测；
- 评分：按源协议的 strict nearest-target 规则逐 root 评分，tie 计错；
- 聚合：先对每个 root 的三个 seed 等权平均，再对 128 roots 等权平均；
- 回传字段：`single_step_baseline_accuracy`。

### 2.2 J2h 两步

- 条件：`confirmation / RR`；固定 lineage 为 `1/2/3`，每个 lineage 恰好 128 roots；
- checkpoint：每个 lineage 使用自己注册的冻结 RR repair checkpoint；同一 lineage 的两步共用
  该 checkpoint，三个 lineage 之间不共享 checkpoint；
- 干预：两步都设 `history=False`；第二步必须输入第一步在该 masked 条件下真实预测出的
  `Q1hat`，禁止用 ground-truth Q1、未屏蔽预测或预存评分替代；
- 评分：按源协议逐 root 计算 strict pass/block assignment，输出失败不得从分母删除；
- 聚合：先对每个 root 的三个 lineage 等权平均，再对 128 roots 等权平均；
- 回传字段：`two_step_baseline_accuracy`。

两项分别聚合，禁止跨实验平均。

## 3. 原始证据与来源绑定

`measure` 接收 J2b、J2h 两个源实验根目录。实现须从根目录定位并校验冻结配置、confirmation
样本、root 顺序和 checkpoint 身份，然后加载数据与 checkpoint 做前向。

历史 `results`/evaluation JSON、`confirmation_summary`、报告及其中分数均不得被读取为测量
输入或事实源。允许复用底层 raw prediction tensor，但仅限其 manifest/hash 能严格绑定到本协议
要求的同一数据内容、样本及 root 顺序、checkpoint、模型输入和干预条件；本包仍须从 raw
prediction 重新评分和聚合。任一绑定无法验证时，必须重新前向。

缺少固定 seed/lineage、root 不完整、checkpoint 不一致、两步数据流错误或预测非有限时 fail
closed，不生成正式回传。低 accuracy 本身不是失败条件。

## 4. 输出合同

`--result-json` 保存服务器内部 provenance、计数、逐 root 测量和聚合凭据。
`--output` 只能包含：

```text
single_step_baseline_accuracy: <percentage>
two_step_baseline_accuracy: <percentage>
```

不得加入第三个字段、历史值、预期值、解释、路径或内部凭据。

## 5. 服务器适配边界

可适配：源根目录内的实际文件位置、Python/CUDA 依赖、缓存、设备、GPU 拓扑、batch size 和
启动方式，并在内部凭据中记录。

不可改变：冻结数据与 checkpoint、固定 seed/lineage、128-root 分母、collapsed action、两步
`history=False` 与真实 `Q1hat` 链、strict 评分、root-first 聚合及最终两字段格式。
