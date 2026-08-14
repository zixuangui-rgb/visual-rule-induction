# 服务器执行交接

先完整阅读 `EXPERIMENT_PROTOCOL.zh.md`，再读取唯一机器事实源
`config/experiment.json`。本包的目标是得到一个可解释、可供后续历史实验复用的
WIN-frame reader 资格结论，不是追求某个单独分数。

## 不可静默改变

- fresh root/D4 划分、全部前序 layout bank 排除、孪生生成和独立统计单位；
- reader 的唯一 evidence、trainer-private 标签和所有隐藏字段边界；
- 三个正式 reader ID、结构、token grid 和共同训练预算；
- root-paired minibatch、epoch 内完整无放回覆盖、固定末 epoch 与全部注册 seed；
- selection 的 root-mean CE 规则和 exact-tie 优先级；
- 必须先冻结 winner，随后三臂 confirmation 分类只作描述且仅 winner 运行闭环；
- 每个外部 V3.2 seed 的 Predictor、DualTargetValue、residual scale 与 encoder identity
  一一绑定并冻结；旧 BeliefHead 不得进入正式 reader；
- learned、uniform、opposite、donor、oracle 与 oracle-opposite 的定义；
- donor 的不重叠 dyad、固定分母、bootstrap 单位、recovery ratio、全部资格门和 LOSO；
- confirmation 后不补训、不换 checkpoint、不调温度、不重选 reader；
- 测试时不更新参数，不把预测或 query 事件加入 reader evidence。

改变任一项都必须记录为协议偏差或建立新协议，不能继续沿用 V3.2.1 名称。

## 可根据服务器环境调整

可以适配 Python/CUDA/PyTorch、V-JEPA loader API、设备与并行方式、mixed precision、
microbatch、缓存和输出路径、Slurm/容器，以及不改变样本顺序、梯度语义、模型输入
或评分的性能实现。一次编码同时导出两种 token grid 是推荐实现；若显存要求必须
拆批，也必须保证来自同一冻结模型、checkpoint 与预处理。

若缺少 seed-matched V3.2 checkpoint、V-JEPA 身份不符、fresh split 与前序 orbit
重合、配对 sampler 被破坏或 confirmation 被提前打开，应停止并报告；这些不是可由
环境适配掩盖的问题。模型低分本身不是无效运行。

## 必须交付

- 数据与 D4 隔离验证 receipt；
- 两种 token cache 的 encoder identity 和内容 receipt；
- 每个 reader、seed 的完整训练曲线、抽样 receipt 和固定末 epoch checkpoint；
- selection 的逐 root 原始分类行、聚合表和唯一 winner receipt；
- confirmation 三臂的描述性分类行；
- winner 的逐 episode 闭环行、oracle headroom/flip ceiling、所有 bootstrap 与 LOSO；
- 最终 qualification、环境记录和所有有意义的协议偏差。

最终结论必须服从协议的能力边界。尤其不能把 `l24` 的相对优势写成“池化 latent
没有信息”，也不能把一次 WIN-frame 读取写成历史理解或 ARC-AGI-3 能力。
