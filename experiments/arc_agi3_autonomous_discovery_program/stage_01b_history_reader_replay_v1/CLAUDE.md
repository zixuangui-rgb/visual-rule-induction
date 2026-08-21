# 服务器 Claude Code 执行交接

先完整阅读 `README.zh.md`、`EXPERIMENT_PROTOCOL.zh.md` 和
`config/experiment.json`。本包只实现 Stage 1B-replay；不要顺手加入 live reader loop、
Predictor、Value、LLM 或新 JEPA 训练。

## 任务

使用服务器保留的 Stage 1A root banks 和五个真实 V3.3 checkpoints，生成新的 frozen
active-history train/selection banks，缓存真实 RGB 的 V-JEPA→T7 logits，按唯一 recipe 适配
HistoryGRU，冻结后 fresh 生成 confirmation，跑完全部 replay arms，最后只返回
`STAGE_01B_REPLAY_SERVER_RETURN.zh.md`。

## 不可静默改变的科学项

- 唯一研究问题、replay/live 边界和声明边界；
- 两个独立 panels、root/dyad 单位、36 cells、规模、split 与 D4/orbit 隔离；
- Stage 1A active collection policy、prefix、L2 snapshot 与所有 frozen downstream；
- P2/P3 时间边界、模型可见字段 whitelist、private/future 禁止字段；
- reader 在 L2 起点只调用一次，branch 事件不写回，但真实 L2 factual updater 保留；
- V-JEPA/T7/V3.3 seed identities、只训练 HistoryGRU、adapted/scratch recipe、固定末 epoch；
- calibration 网格、五 seed ensemble、所有 arms/controls/LOSO；
- candidate intents、one-action-replan、root cap、失败计分和完整分母；
- primary estimand、root-first 聚合、bootstrap、阈值、状态机和 fresh confirmation 时序；
- 所有 arms 无论早期性能如何都完整运行，不选择 confirmation seed、删失败行或补 roots。

改变这些内容必须登记 protocol deviation；正式结论为 `CONTRACT_INVALID`，或在查看
confirmation 前建立新的协议版本。

## 可以按服务器环境适配

- Python/PyTorch/CUDA/torchvision 兼容版本；
- V-JEPA 等价 loader API、device、单卡/多卡、混合精度和 microbatch；
- cache、日志、artifact 路径，SQLite/Parquet/流式存储和压缩；
- Slurm、容器、worker、shard 数、并发顺序和断点恢复；
- 保持 RGB、49×768 pooled feature、T7 logits、row identity、随机域和评分完全等价的性能改写；
- 为环境故障添加诊断和 tiny smoke。

不要求 clean Git、固定 GPU、单卡、固定绝对路径或下载方式。科学源码可以为服务器兼容
修改，但必须在 reader freeze 前完成、通过 golden parity，并在最终报告记录。墙钟 timeout
不是 scientific budget；可调整资源，不能截短注册 epoch、branch cap 或 rows。

## 最小上游输入

1. Stage 1A 实验目录及其可审核 root manifest；
2. 五个真实 V3.3 `seed_*.pt`；
3. 与配置身份相符的冻结 V-JEPA 权重和可兼容 loader。

当前 Git 不含这些大工件。缺少时先恢复或重跑上游；不能用 mock/random weights 正式评分。
Predictor、DualTargetValue、V3.2 controller 和旧 V3.3 root bank不是输入。

## 执行原则

按 README 的命令顺序执行。Formal confirmation 必须晚于全局 freeze。若改写并行/存储，
先在 tiny data 上与 reference runner 对齐 row IDs、prefix bytes、beliefs、actions、events、
costs 和 score。恢复只补同一缺失 row，不能按分数选择性重跑。

confirmation `prepare` 必须一次生成两个注册 panel，并会原子消费 freeze receipt 的一次性
opening；不得保存未打开副本以生成多个 confirmation banks。最终 scorer 会从冻结
cache/checkpoints 全量重算 rows，相关计算较慢是预期行为，不能改为信任手写 summary 或
只抽查高分 rows。

低分是结果，不是中止理由。只有 private/future leakage、split/orbit overlap、错误 checkpoint、
prefix/arm 不配对、branch writeback、错误分母、非有限输出或不可恢复基础设施故障可以暂停。

## 最终回传

保留全部 raw artifacts 在服务器。显式填写 `runtime_metadata.json` 的 engineering adaptations、
protocol deviations、incidents 三类 ledger；没有事项也写 `NONE`。用正式 scorer 直接生成唯一
Markdown，逐项核对 `SERVER_RETURN_TEMPLATE.zh.md`，不要手写有利结论或猜测缺失字段。
