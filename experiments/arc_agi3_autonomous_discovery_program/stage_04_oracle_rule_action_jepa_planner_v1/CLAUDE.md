# Stage 4 服务器 Agent 执行合同

开始前完整阅读：

1. 工作区 `EXPERIMENT_DESIGN_AND_HANDOFF_PRINCIPLES.zh.md`；
2. 本目录 `EXPERIMENT_PROTOCOL.zh.md`；
3. `config/experiment.json`；
4. `RESULT_CAPSULE.zh.md`；
5. 服务器上实际 V-JEPA source/checkpoint 与当前 SwitchDoor environment 工件。

`config/experiment.json` 是唯一机器科学事实源。README 与本文只解释配置；不得因运行方便改变 population、
arms、训练、分母、分析或判据。

## 任务

完成 frozen V-JEPA latent cache、三个 shared StateValue jobs、两臂 × 三 seed 的六个 predictor jobs、
validation rehearsal、全局 freeze、一次 confirmation evaluation、root-first score，并且只回传自动生成的
`stage4_result_capsule.json` 与 SHA-256。

不要顺手加入 LLM/Reader、旧 semantic predictor、额外 arm、pixel decoder、recursive rollout、RL、
test-time update 或更大 population。服务器 Claude Code 可以修复 loader、设备与调度接口，但不能扩展
科学问题。

## 不可改变的科学项

- 唯一 oracle-rule-conditioned one-step V-JEPA latent/action 研究问题与 claim boundary；
- 登记 SwitchDoor physics、renderer、two mappings、open-only response 与五动作顺序；
- canonical topology orbit 独立单位、prior exclusion、split/root/RGB 零重叠与两 visual twins；
- 每 root 的固定 causal cube、rule-twin 同输入合同、transition kinds 与 confirmation unique fork；
- 冻结 V-JEPA checkpoint/source、完整预处理与 pooling、latent shape、encoder frozen 与 target stop-gradient；
- Predictor 输入严格限于 current latent、candidate action、typed rule condition；
- Full/blind 同容量，除 rule id 外配对初始化、数据、batch order、optimizer budget 和 final epoch 全同；
- 每 seed 一个只在 unique real successor latents 上拟合 rule-independent robust potential 的 shared StateValue；Value 不见 rule/action/private state；
- 五动作均调用 predictor，冻结 Value 评分，登记 tie-break；本包离线选择将执行的第一动作，不声称实际 step/reobserve；
- exact engine 只用于资格化、生成 gold 与评分，绝不进入 model/planner inference；
- 全部注册 jobs、固定分母、model failure 计错、root-first aggregation 与 paired bootstrap；
- 七项 mandatory support 的完整报告、仅显式带阈值项目参与 promotion、promotion rules 的非 validity-gate
  身份与自动 result-state 语义；
- validation 不选择、confirmation 只在全局 freeze 后暴露、正式运行一次、不得选择性重跑；
- raw 工件留服务器、capsule-only 回传与证据等级措辞。

以上任一项必须改变时，停止并登记 protocol deviation；不得静默修改后继续使用 v1 protocol ID。

## 允许适配的工程项

- Python、PyTorch、TorchVision、CUDA 与 V-JEPA loader 的兼容版本/API；
- CPU、单卡、多卡、DDP/FSDP、混合精度、gradient accumulation、worker 与 batch/cache 优化；
- 容器、Slurm、scheduler、launcher、日志、data/latent/checkpoint/artifact 路径；
- 不改变样本顺序语义、更新次数、输入/输出合同和 checkpoint identity 的断点恢复或并行；
- 为当前服务器接口增加自包含薄 adapter；latent receipt 必须记录 cache 当时的 adapter 源码 SHA，并与
  freeze identity 完全相同。

不要把 clean Git、固定绝对路径、特定 GPU 型号、单卡、离线 cache 或某个框架内部 tensor 名称设为
启动硬门。唯一例外是配置明确要求登记的 V-JEPA model source subtree 与 source commit 一致，因为该处
tracked/untracked 改动会直接改变表示；服务器 loader 适配应放在被 freeze hash 的薄 adapter 中。V-JEPA
checkpoint bytes 必须匹配配置登记 SHA；loader API 与文件位置可以不同，但不能只靠 operator 自述替代
实际身份检查。

## 执行顺序

1. 填写 runtime，运行 `audit-design --full-cubes`；核对科学 config、环境、root roster、cube、split/RGB isolation、
   encoder identity 和实际设备可用性。
2. 对 `train`、`validation`、`reserved_smoke` 运行 `prepare`，再分别运行 `cache-latents`。不得提前生成
   confirmation。
3. 运行 `smoke --runtime ... --artifact-root ...`，只检查真实 encoder latent 与 Predictor/Value 各一次有限
   forward/backward，receipt 必须记录零 optimizer update；不得据其数值选择结构或阈值。
4. 运行一次 `train` orchestration，完成 config 注册的 3 个 Value 与 6 个 paired predictor jobs。每个 job
   保存 final-epoch checkpoint 和 optimizer/update/data identity；低分或 collapse 不能取消其余 jobs。
5. 对 validation 运行 `evaluate` 作为固定 rehearsal；可以修复合同或工程错误，但不能按分数选择 seed、
   epoch、architecture、metric 或 promotion threshold。
6. 运行 `freeze`，绑定当前 artifact root、config、全部科学实现与 environment/encoder adapter、pre-confirmation
   dataset/latent/smoke/training/validation receipts、predictor/Value final checkpoints、planner、scorer 与
   checkpoint registry。Freeze 会安全加载权重并核对实际 tensor-state SHA、metadata、residual scale 与
   training summary；不得用另一个 run 的 receipt 解锁本 run。
7. 只凭该 freeze receipt 生成并缓存 confirmation；然后对完整两臂 × 三 seeds 执行一次 `evaluate`。
   Evaluation 必须自动生成绑定 confirmation manifests/latents、raw SHA、freeze SHA 与 checkpoint/code
   registries 的 execution receipt。
8. 用 `score --input ... --freeze-receipt ... --output stage4_result_capsule.json` 核对 execution receipt、固定
   分母、完整 root/seed/arm/cell roster、五候选 receipts、root-first analysis、mandatory support 与自动
   result state。
9. 核对 canonical capsule 与 CLI 输出 SHA-256，原样转达二者；不要另写人工结果摘要。

四个 split 的 root-manifest SHA 与 transition-semantic SHA 已写入唯一科学配置。Semantic digest 覆盖
raw RGB/state/action/gold/distance/pair 语义但排除 PNG 压缩 frame ID；实际 PNG 必须通过 decoded RGB SHA
检查。不要把 zlib 差异当科学失败，也不能同步修改 manifest 与 dataset receipt 来改写真值或换帧。

正式命令示例见 `README.zh.md`。并发完成顺序可以改变，但注册内容、配对顺序语义、更新预算和评分分母
不能改变。

Confirmation 是公开可复现的 procedural freeze，不是 secret/blinded holdout；不要把“freeze 后才正式执行”
写成执行者事前无法知道 roots。

## 失败与恢复

非法/非有限 predictor 输出、五动作 collapse 或错误动作属于模型结果，保留在固定分母并计错。OOM、进程
崩溃、文件系统中断或 checkpoint 暂缺属于基础设施未完成，不得伪造成 model-failure row。

在 config、implementation、data、latent、initialization 与 checkpoint binding 完全相同时，可验证已有
完整工件并只补齐缺失工作；已有工件内容不同不得覆盖，也不能只重跑低分 cells。Confirmation 暴露后的
科学改动必须建立新协议版本。

Rule-twin 输入不一致、future/gold/private 泄漏、split overlap、full/blind 不配对、encoder/target 更新、
Value 泄漏、planner exact bypass、候选 receipt 或固定行缺失、confirmation 早于 freeze 均应 fail closed，
输出 `INVALID_EXECUTION_CONTRACT` 而非性能解释。

若基础设施尚未补齐，不运行正式 score，也不生成 result capsule；只报告明确标为“非实验结果”的结构化
execution status 与聚合停止阶段/原因。不要把它伪造成配置登记的 result state。CUDA/依赖/路径适配应写入
engineering adaptations，不应写成 protocol deviation。

## 服务器保留与最终回传

服务器保留全部 roots、RGB、latents、rows、logs、checkpoints、predictions、planner receipts、scores、
bootstrap payload、freeze/execution receipts 与 runtime journal。不要回传 root IDs、样本级数据、RGB、
latent、逐动作记录、checkpoint、stack trace 或机器凭据。

最终只原样转达：

1. `stage4_result_capsule.json` 的完整 canonical JSON；
2. CLI 报告的该文件 SHA-256。

Capsule 必须由 scorer 从服务器 raw 工件生成，不能手填 estimate/CI、删去不利 support 或另造第二份结果
Markdown。它表示服务器内部已完成正式 evaluation、登记的 receipt/roster 检查与聚合，不表示服务器执行了
第二套独立模型重放，也不表示接收端完成了独立 raw-data replay。
