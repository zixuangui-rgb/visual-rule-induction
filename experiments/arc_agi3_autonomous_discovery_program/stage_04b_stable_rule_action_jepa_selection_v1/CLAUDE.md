# 给服务器 Claude Code 的执行合同

## 任务

完整执行 Stage 4B：开发候选训练与评估、确定性初选、选中结构的稳定化训练、最终
selection lock、fresh L3 confirmation、冻结、正式评估与评分。负结果也必须完成并
报告。

运行前先读：

1. `EXPERIMENT_PROTOCOL.zh.md`
2. `config/experiment.json`
3. `README.zh.md`

## 不可自行改变

- 研究问题、P0–P4/V0–V2 roster 与两条 learned arms；
- Stage 4 train/development split 的角色和旧 confirmation 已暴露的标记；
- fresh confirmation 必须晚于 selection lock，且排除登记 orbit union；
- predictor/readout/direct-policy 输入 allowlist；
- initialization/order/readout seed 的角色、完整 Cartesian job block 与 update 预算；
- paired loss、train-only scales、登记 checkpoint 候选和 deterministic selection；
- root 与 initialization seed 是正式统计维度，cell/action/twin 不是独立 n；
- raw 缺失或模型失败不得移出分母；
- primary estimand、bootstrap、资格规则、结果状态与 claim boundary；
- nearest-successor 与 direct policy 只能作为诊断。

改变这些内容必须记录为新协议或科学偏差，不能静默继续沿用本 protocol ID。

## 可以根据服务器调整

- Python/PyTorch/CUDA 兼容版本；
- 单卡、多卡、Slurm、容器、job array 和运行顺序实现；
- device 字符串、缓存、日志、artifact 路径和 batch 的工程拆分；
- V-JEPA 加载 API 的兼容改写，只要 checkpoint、preprocess、pooling 与输出一致；
- 不改变模型输入、优化更新、样本暴露和输出的性能优化；
- 断点恢复与失败 job 重启，但不得只重跑低分样本、seed 或候选。

无需 clean Git、固定 GPU 型号、固定绝对路径或离线缓存。环境适配应写入 runtime
记录；只有影响科学比较时才作为 deviation。

## 必须审计

- `audit-design` 通过，fresh exact H1 覆盖全部登记 decision cells；
- train scales 只使用 Stage 4 train，并在 selection lock 时从绑定 rows/latents 重算；每个
  development receipt/checkpoint 中记录的四个实际 scale 值必须精确相同；
- 每个 schedule 必须由冻结 train rows、登记 sampler、seed 与完整 horizon 重算；paired
  schedule 每 epoch 无放回覆盖全部 pairs；
- 同候选/seed/order 的 oracle/blind 初始 state、schedule、steps 一致；
- initial selection 恰含 300 份登记 metrics，final/lock 恰含同一 300+96 份 roster；
- initial selection 不含 stabilized 或 fresh confirmation 数据，lock 必须从绑定 metrics、真实
  checkpoints、job receipts、train-scale receipt 与 development split receipts 重算 winner；
- 每个 metric 字段必须覆盖由 development transitions 推导出的精确 root 分母；point-readout
  `training_examples` 必须等于 train rows 的 unique-successor 数，不能信任 receipt 自报范围；
- development capsule 必须在 lock 成功后由该 lock 派生，不能直接信任手写 selection JSON；
- selection lock 时 confirmation 尚未 materialize；
- confirmation canonical orbit 与 decoded RGB 均无旧数据重叠；
- freeze 不只核对 roster，还必须逐个读取全部登记 confirmation checkpoint 实体并验证 state、
  lineage 与 optimizer-step 分母；
- confirmation job 始终复现 40-epoch horizon，再读取 lock 指定的 epoch 20/40 checkpoint；
- scorer raw Cartesian keys、固定分母和 receipt SHA 全部一致；
- 模型输出失败计错且禁止完整 qualification，基础设施缺行使 binding 无效；
- 主要效应在全部 order seeds、至少五个 readout seeds 上方向一致。

所有 development metric 必须由 `evaluate-development` 对对应 checkpoint 实际生成。Lock
负责输入、分母、lineage、文件完整性与确定性选择的 fail-closed 校验，但不声称能在不重跑
全部推理的情况下证明一个蓄意伪造的合法数值；执行 Agent 在“确实运行登记 evaluator”这一点
上是可信合作者，必须保留服务器日志供内部追溯。

## 最终产出

服务器内部保留所有 artifacts。只向用户转达：

- `stage4b_development_capsule.json`
- `stage4b_confirmation_capsule.json`

不要回传 root/frame IDs、RGB、latents、逐 cell/seed arrays、checkpoint、路径或日志正文。
可以补充一句运行环境摘要与 deviation 数量，但不得自由改写 capsule 的科学结论。
