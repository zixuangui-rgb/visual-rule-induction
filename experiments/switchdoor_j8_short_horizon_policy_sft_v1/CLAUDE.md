# 服务器 Agent：J8 执行合同

先读取 `config/experiment.json`，再读取 `EXPERIMENT_PROTOCOL.zh.md`。配置是唯一机器事实源。

## 要完成的工作

1. 绑定配置指定的 J6 起点、J2f predictor、V-JEPA 与语言模型 artifact，并记录实际身份；
2. 实现 fresh root 生成、split/orbit/渲染隔离、oracle 可解性和可见输入审计；
3. 保证策略接收完整 query observed latent-action history，不能只给当前帧和动作字符串；
4. 生成五个 one-step action branches，并验证两臂除 branch latent 数值外完全配对；
5. 顺序完成 preflight、dev 裸基线、两臂三 seed 固定训练、最终 confirmation；六个 checkpoint
   冻结前不得阅读 confirmation 私有内容、导出评估输入、运行其评估，或用其修改
   prompt/recipe；参考生成器会早期物化这些文件，所以这是显式的流程隔离要求，
   不得宣称为 OS 级密封；
6. 实现五候选条件似然、固定 decision controls、真实环境闭环与 root 级 paired bootstrap；
7. 保存配置、实际运行说明、原始预测/轨迹、checkpoint 身份、逐 root 分数和最终 Markdown 报告。

参考实现位于 `src/j8_policy/`，可先运行 `python -m j8_policy --help` 查看主流程。正式数据
生成默认读取包内 `upstream/prior_semantic_orbits.json`（覆盖既有 J2--J7 的 6,620 条
完整布局语义轨道）；正式训练与评估必须使用
`cache-latents` 生成的 content-bound manifest，而不是一个无法核验内容的裸目录。

服务器需要补两个环境接口：

- V-JEPA batch encoder factory：输入已核验 PNG 路径，输出同序 `[B,49,768]`；
- closed-loop environment factory：内部持有私有 scenario；`reset` 返回注册 task ID 以及初始
  Q0 RGB 路径/哈希，
  `step` 只返回真实 896 RGB PNG 路径、内容哈希、terminated 和 success。它不能生成
  模型可见文字或 latent；runner 从冻结 artifact 取得公开目标、support/Q0，并使用注册
  encoder factory 编码后续 RGB。

包内参考环境 factory 为
`j8_policy.reference_environment:create_reference_environment`。正式闭环开始前，runner 会用
注册帧校准现场 encoder 与 cache，并用 reset RGB 复核 Q0；不要删除这两项身份检查。
所有读取 latent 的正式命令都必须传 encoder attestation，并自动审计当前 split 的
PNG→latent 绑定。
参考代码无法在不控制服务器 loader 的情况下证明任意 factory 诚实加载了 V-JEPA。
你必须使用受控 loader，现场核对 config 中的 source commit/checkpoint SHA-256，并在最终
报告中写明这项外部 attestation。不得把 cache/live 一致性误称为权重真实性的独立证明。

`response_critical` 不要求逻辑上不可能的“双向规则迁移都失败”或同一 TaskState 下首动作
必然不同；它要求完整 history、每条 response edge 至少一个明确记录的失败迁移方向，并单独
报告该 role。不要把这个边界改回会导致生成器无限拒绝的旧条件。

## 不可自行改变

- 四个阶段的顺序和数据角色；
- root 数量、C0–C3、两个任务、每任务一 MOVE 加一 INTERACT 训练决策；
- 冻结 RNG 的每-role随机 D4 朝向及分布报告（不强迫机械均匀）；
- 完整 support 与完整 query observed latent-action history；
- predicted/current-repeat 两臂定义及唯一差异；
- JEPA/J2f 冻结、J6 起点、projector+rank-16 LoRA 训练范围；
- 三个配对 seed、固定三个 epoch且不用 dev 选 epoch；
- 所有 arm-specific artifact 加载完成后重置配对 seed，不得让 predictor 加载破坏
  两臂 LoRA dropout 的配对随机流；
- 五动作候选似然、主指标、主比较、root 统计单位和两个固定 decision controls；
- train/preflight/dev/confirmation 分别导出的 records，不得把 confirmation 私有标签并入
  训练所读取的文件；
- 固定分母、无答案内容 retry、无性能门和声明边界。

若这些科学项必须改变，请明确记录为协议偏差或新实验，不能继续使用正式 J8 结论。

## 可以适配

依赖版本、兼容模型加载 API、单机或分布式执行、设备拓扑、microbatch/梯度累积、缓存、
artifact 布局、调度、attention backend、候选批量评分和故障恢复方式都由服务器决定。
适配必须保持配置规定的全局有效 batch、样本/seed/epoch预算、模型可见语义和两臂公平性。

分数低不能停止后续阶段。只在数据泄漏、身份/配对/分母错误、冻结或训练范围被破坏、偷看
未来、非有限计算或基础设施故障时修复并补齐同一冻结集合。
