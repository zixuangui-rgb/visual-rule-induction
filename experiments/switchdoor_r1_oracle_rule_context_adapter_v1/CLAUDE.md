# 服务器执行 Agent 说明

先读 `README.zh.md`、`EXPERIMENT_PROTOCOL.zh.md`、`INTERFACE_CONTRACTS.zh.md` 和
`config/experiment.json`。本包是参考实现；能力强的服务器 Agent应修复环境接口并留下
receipt，但不能静默改变实验问题。

## 不可改变的科学项

- 四规则 Rule API、factorized two-hot code 和 null bypass；
- 4096/512/1280 root 生命周期，以及 confirmation 的 post-freeze 解封；
- 每 root 八 context×四 rule 的完整 32-row panel；
- 三 lineage×五 seed×三 arm；成功项 2048 fixed-final updates、32 roots/update、16 无放回
  passes；注册数值失败项冻结最后有限状态并固定计 0，禁止替换或重跑；
- context-native 4384-param Adapter 是唯一训练模块类型；
- correct/blind/shuffled 的配对比较和唯一 frozen shuffled artifact；
- source 三组 Predictor→decoder 一一 pairing，不做 3×3、不择优；
- root/orbit/stratum 身份、固定分母、root 级分层 bootstrap 和预注册资格门；
- 真实 observation 与 predicted successor 的事实边界。

## 可以适配的工程项

- Python、CUDA、PyTorch、单/多卡和进程启动方式；
- checkpoint loader、renderer factory、cache 路径和 batch tensor layout；
- micro-batch、gradient accumulation 和 worker 数，只要每步仍等价于 32 个完整 roots；
- 兼容的日志、调度器外壳和存储后端。

任何适配都要在 runtime receipt 记录。若适配改变输入语义、唯一训练模块、root 估计量、
固定更新数、来源模型状态或评分分母，停止并登记新协议，不得称作环境修复。

## 必须按顺序执行

1. validate config、E0 round-trip/解释器/strict-neutral audit；
2. 用 runtime 的显式前序 orbit commitment 生成 train，随后生成 validation；
3. 物化 renderer-neutral frame requests，核验 salient-896 factory 与冻结 encoder；
4. 核验三个 J2f lineage、三个 decoder，并锁一一 compatible pairs；
5. 生成并冻结唯一 shuffled schedule artifact；
6. 从 train-only strict target deltas 冻结 neutral tau，并保存全部 4096 个 root values；
7. 收齐全部 45 个注册终态：成功项 fixed-final；明确数值失败项保存 failure receipt 并计 0；
   不 early-stop、不挑或替换 seed/checkpoint；
8. 冻结 checkpoint registry，跑一次 validation 协议演练并保存完整 report；
9. 确认实现不再改动后冻结与 validation 相同的 analysis code；unlock 必须重新验证并绑定
   registry、train/validation feature receipts、neutral tau、validation report 和 analysis
   freeze，随后才可单独生成 confirmation；
10. 物化并绑定 confirmation feature receipt，随后一次性跑完整
    latent/effect/neutral/flip panel、root bootstrap 和最终状态机；functional 在本 revision
    固定不可判定，不得另接通用 planner 工厂。

validation 只能做协议演练。发现实现错误时必须作废相应协议实例并换 fresh
validation/confirmation；不能看过 confirmation 后原地修补再继续。

## 完成定义

本地 compile/smoke 只证明代码合同。只有服务器真实 checkpoint、完整数据、全部训练、
逐 root 原始行和最终 bootstrap report 都绑定后，才有模型结果。无论分数高低都完成
注册 panel；低表现不是实验无效或自动重跑理由。
