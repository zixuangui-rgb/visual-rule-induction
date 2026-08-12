# 服务器 Claude Code 交接

先读 `EXPERIMENT_PROTOCOL.zh.md`，再读 `config/experiment.json`。请完成数据生成、V-JEPA latent 缓存、三 seed 训练和最终 confirmation，保存 checkpoint、训练曲线、逐 episode 结果及最终 JSON/Markdown 总结。

## 科学项：不要静默改变

- 任务始终是一按钮、一门、固定规则和固定绿色目标；模型不接收历史、规则/目标文字、坐标或符号状态。
- split 单位是布局 root；walls/button/door/goal 相同的 D4 等价棋盘不得因起点不同而跨 split；confirmation 不参与训练、epoch/超参选择。
- 两条主线共享冻结 encoder、布局、state-action transition 集、注册 seed、动作顺序和闭环动作预算；Value 与 Direct-Q 共享 cost-to-go 标签。
- `Action-JEPA + Value` 与 `Direct-Q` 的定义、oracle-next 的诊断身份、主指标、固定分母及 conditional-on-registered-seeds 的 layout-root paired bootstrap；同时报告每 seed 差异。
- Predictor 训练后冻结；Value 只用真实 latent 训练；每步执行后都用真实 RGB 重新编码。
- 保留 oracle cost-to-go 强监督，不替换成 sparse-reward 学习；本轮不是 goal discovery。v1 故意不做 capacity/compute matching，不要在本次运行中自行增加新 arm；报告 P/V/Q 参数量和 optimizer steps，并把结论限制为 recipe-level 比较。
- 不因分数低而停止或删除失败 episode。
- 在生成 confirmation latent 前冻结科学代码、config 和三个 checkpoint；此后任何科学项变化都作为新实验或明确协议偏差，不在原 confirmation 上迭代。

若这些内容必须改变，请在报告中明确写成协议偏差或新实验。

## 工程项：按服务器实际情况调整

可调整 Python/CUDA/PyTorch 版本、V-JEPA loader API、缓存和输出路径、单卡/多卡、microbatch、并行、混合精度、调度与性能优化。自定义 loader 必须加载 config 注册的同一 source commit 与冻结 checkpoint，并保持预处理、pooling 和 feature contract；训练/选择与 confirmation 使用同一实现。可以重构其余参考代码以适配环境，只要上面的科学语义不变，并在报告中记录实际实现。

本包刻意没有加入恢复系统、发布级 manifest、固定绝对路径或硬编码 GPU。只需保证真实运行身份可说明、比较公平、原始结果可复核。
