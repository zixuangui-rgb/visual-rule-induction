# 服务器 Agent 交接

先读取本目录 README/协议，再读取唯一机器事实源
`../_shared/switchdoor_j6_method_core_v1/config/suite.json`。不要创建第二份共同 config，
不要读取或修改 J6.3。

你的工程任务是把现有模型栈接到 `switchdoor_j6_method_core.runner.TensorBackend`。
核心已经决定数据 schedule、loss reduction、prompt、2+5阶段、冻结、receipt、四候选
评分与 confirmation 顺序；不要在 backend 中另写一套。允许适配模型加载、设备、
分布式、microbatch、缓存和路径，并把实际适配/attestation写入运行记录。

先用 smoke backend/小型合成输入验证接口，再用真实 backend 跑正式数据。性能不佳
不得触发跳过后续 arm/seed；泄漏、错身份、非有限值、分母变化或运行错误才需停止修复。
