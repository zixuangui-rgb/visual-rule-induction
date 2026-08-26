# SwitchDoor 单任务 A/B 实验交接说明

状态：本文件是入口说明，不复制科学数字。唯一机器科学事实源是
[`config/experiment.json`](config/experiment.json)，人类可读合同是
[`EXPERIMENT_PROTOCOL.zh.md`](EXPERIMENT_PROTOCOL.zh.md)。二者冲突时必须停止，不得自行猜测。

## 本包实际回答什么

本包把原先过于耦合的单任务闭环拆成两个独立实验：

- **实验 A** 只训练 Qwen3.5-9B 的 Reader LoRA。真实 RGB 经冻结公开 parser 形成事实事件，
  Reader 只输出 typed rule 与事件引用；verifier、belief、精确动力学和 BFS planner 均不训练。
- **实验 B** 不使用 Reader，直接提供 oracle typed rule，只训练容量很小的三类开门 effect
  predictor；移动、goal status、导航和视觉 encoder 均不训练。

A、B 可以并行执行，不共享 learned checkpoint，不互相用 confirmation 选模型，也不联合训练。
把冻结 Reader 与冻结 predictor 接成完整 learned 闭环属于未来协议 C，**不是本包任务**。

同目录的 `rule_conditioned_predictor_baseline_v1/` 是较早的独立参考包，不属于本 handoff；
服务器不得把它的配置、入口或结果混入本次顶层 A/B 实验。

## 代码边界

```text
config/experiment.json                    唯一机器科学合同
src/switchdoor_ab/config.py               合同校验与 config 身份
src/switchdoor_ab/topology.py             canonical topology-v2 registry / D4
src/switchdoor_ab/parser.py               只读公开 RGB 的确定性 parser
src/switchdoor_ab/contracts.py            fact ledger / typed rule / verifier / belief
src/switchdoor_ab/planning.py              固定 public-state BFS
src/switchdoor_ab/reader.py                Reader schema、数据与 Qwen LoRA 参考训练
src/switchdoor_ab/experiment_a.py          A 三个 arms 与两个 paired assays
src/switchdoor_ab/experiment_b.py          B MLP、blind、exact-next 与 checkpoint
src/switchdoor_ab/stats.py                 A 的 root-first 与有限 prompt/query census
src/switchdoor_ab/cli.py                   最小服务器入口
environment/three_level_switchdoor_generator_v1/
                                            冻结物理、renderer、live API 与 Web
```

v2 只改变 D4 之前的公开 topology，并复用 v1 的 `WorldSpec`、`step`、solver 和 renderer；不得
复制第二套状态转移。v1 固定模板仍可用于 Web 体验，但不能替代 v2 正式 roots。

## 不可改变的科学项

- public observation 只有当前 RGB、动作集合、status、previous action；
- hidden mapping、root、split、符号地图、未来帧和 oracle action 不进入模型输入；
- fact ledger 只接受已经真实发生的事件，prediction 不能更新 belief；
- A 的唯一训练参数是 Reader LoRA，B 的唯一训练参数是 tiny predictor；
- A Reader assay 是 10 个训练见过的唯一事件 prompt（`1/1/4/4`）/ 4 个 History pairs 的有限 census，
  不是 held-out history/root 泛化；
- A Reader 只在 L1 acquisition 调用；正式 episode 只有 9 个 train-set 签名、每 learned arm cell
  2 次 call，L2/L3 禁止 Reader query；
- A 的所有 arms 在 L1 都必须先完成 informative red-switch probe，才允许直达 goal；
- same/cross twins、arms、seed、预算与 scorer 配对；
- Reader 模型失败、超时、格式错与可完整重放的 episode 失败留在固定分母；无法重放的
  deterministic parser/planner 停止是待原样恢复的基础设施缺 cell，不能进入性能分母；
- A 以 canonical root 为独立单位，B 是完整有限语义表 census；
- 不以低分、负结果或恒猜作为停止后续已登记条件的理由。

## 服务器可以适配什么

服务器 Claude Code 可以按现实适配 CUDA、Transformers 兼容 API、dtype、attention backend、
单/多卡、调度器、缓存、路径、日志和断点恢复。适配必须写入回传；若改变研究问题、模型输入、
训练变量、arm、split、seed、分母或 scorer，则属于协议偏差，不能静默继续。

模型基座可以用服务器本地路径绑定，但必须确认它确实是配置登记的 Qwen3.5-9B 身份并记录
checkpoint/revision。不要把特定绝对路径、GPU 型号或 clean Git 当作科学硬门。

## 推荐执行顺序

1. 阅读工作区总原则、`CLAUDE.md`、协议与机器配置；
2. `audit-config`、`audit-reader-signatures`、穷举 topology D4 审计和全量测试；
3. 生成 A 的 train/development facts；
4. A、B 分别跑三个固定 seed；
5. 在 development 适配接口，固定最终 epoch checkpoint，不选最好 seed；
6. 用 `freeze-a` 冻结数据、prompt、checkpoint、runner、预算、scorer 和运行顺序；
7. 完整跑 A confirmation 一次，同时完成全部 A arms/assays；
8. 对 B 报告完整 120-cell census、6 个 rule-flip pairs 与 840 行 raw predictions；
9. 按 `SERVER_RETURN_TEMPLATE.zh.md` 返回一份 Markdown。

具体命令见 [`README.zh.md`](README.zh.md)。

服务器执行 A 时必须以独立进程落实配置登记的 120 秒硬超时，并只对同一 freeze 下缺失的
注册 cell 做原样恢复。参考 CLI 的 `max_time` 是软停止且结果在完成后统一写出；把它适配成
逐 cell 原子落盘属于允许且建议的环境层工作，但必须保留固定分母和 incident ledger。

## 证据边界

以下都不是正式模型结果：代码存在、测试通过、topology 可解、oracle 通关、scripted Reader
smoke、Web 人工通关，以及 B 的本地开发 smoke。只有绑定实际 checkpoint、固定分母和原始
rows 的正式运行才是结果。

A 最多支持“在未用于训练的 canonical downstream roots 上，经有限 train-seen prompt 功能
资格化的 Reader 所形成的 verified belief 可在 exact downstream 下跨关复用”；它不支持
Reader 对未见 history/root 的泛化。B 最多支持“tiny predictor 能拟合并消费注册有限 effect
表中的 typed rule”。因为没有协议 C，不得声称完整 learned Reader→predictor→planner 系统
已经成立。
