# 服务器 Claude Code 执行交接

先完整阅读 `README.zh.md`、`EXPERIMENT_PROTOCOL.zh.md`、`config/experiment.json` 和
`SERVER_RETURN_TEMPLATE.zh.md`。本包只做 Stage 2 oracle-rule-conditioned action；不要
顺手接 Stage 1B reader、Predictor、Value/RL、开放规则或 test-time update。

从本包目录安装时同时安装仓库根共享 physics 包与本包 runtime extra：
`python3 -m pip install -e ../../../ -e '.[runtime]'`。可按服务器包管理方式等价安装，但
`visual_rule_baseline` 必须解析到本次 source commit 中的共享实现。

## 任务

根据服务器现实适配 V-JEPA 与 Qwen loader，materialize 并审核注册数据，缓存所有真实 RGB
latent，完成配置登记的 21 个 checkpoint、直接决策评估与自然 response 闭环评估；冻结后
fresh 生成 confirmation，统一评分，最后只返回 `STAGE2_SERVER_REPORT.md`。

V-JEPA adapter 的 `identity` 应逐项回报 config 中的 model/revision/checkpoint、input/native/
pooled shape、preprocess、pooling 与 frozen 状态；loader API 可以变，但这些语义不能只靠路径名
推断或省略。

参考代码表达科学合同，不假设服务器必须使用某个 CUDA、目录、GPU 拓扑或 launcher。
遇到兼容问题时优先做等价工程适配并记录，不要因本机路径或库内部 API 不同停掉实验。

## 不可静默改变的科学项

- 唯一研究问题、oracle-rule 边界、最高 claim 与明确排除项；
- `visual_rule_baseline` physics/renderer、typed rule/GoalSpec schema 与候选动作语义；
- 当前 observation、完整真实因果历史、公开字段白名单和所有 forbidden fields；
- base root 独立单位、四个 decision panels、同 prefix 配对、自然 response episodes；
- split/root/orbit/frame 隔离、blocking/RNG 域和 confirmation 只在全局 freeze 后暴露；
- 冻结 encoder/base/embedding/lm head、projector/LoRA 范围和同 seed paired initialization；
- 全部 recipe × seed、固定末 epoch、无 dev 选择、无 early stopping；
- 候选似然动作选择、完整 optimal-set marginal loss、gold-rule environment 和 one-action-replan；
- 主 estimand、固定分母、root-first 聚合/bootstrap、全部支持面板与结果状态；
- 不论中途性能如何都完成全部注册 checkpoint 和 arms，不删失败预测、不补高分 roots。

若必须改变以上任一项，先判断是否仍回答同一科学问题。会改变答案时，写入
`protocol_deviations`；本次正式状态必须为 `CONTRACT_INVALID`，或在查看 confirmation 前
建立新的协议版本。不得静默修补后沿用原 protocol ID。

## 可以按服务器环境适配

- Python、CUDA、PyTorch、Transformers、PEFT 与 V-JEPA 的兼容版本和 loader API；
- 单卡/多卡、DDP/FSDP、sharding、gradient accumulation、混合精度和 attention backend；
- cache、log、data、checkpoint、artifact 路径及兼容的存储/压缩格式；
- Slurm、容器、scheduler、worker、断点恢复和不改变样本语义的性能优化；
- microbatch，只要保持配置中的 global effective batch 与训练样本顺序语义；
- 额外 tiny diagnostics，以及在正式 freeze 前完成并记录的等价 bug fix。

不要求 clean Git、固定绝对路径、固定 GPU 型号、单卡、特定下载方式或每次对全部权重重复
hash。必须绑定配置要求的实际模型/encoder identity。参考 loader 支持登记 model ID + commit
revision，或由 Hugging Face 本地 cache 正式解析出的同一 repo/revision snapshot；若服务器使用
不同镜像布局，可等价适配 loader，但须生成机器可审核的 repo/revision evidence、纳入冻结的
implementation files 并记为 engineering adaptation。V-JEPA checkpoint bytes 必须匹配登记
SHA；不能只用 operator 自述替代机器身份。

参考 Qwen loader 的 `load_kwargs` 只接受 device、memory、cache、attention backend 等环境项；
不得用 `config`、`state_dict`、mismatched-size、quantization、variant、subfolder 等参数替换登记
权重语义。服务器若需不同的等价加载路径，可以修改 adapter 并按上段冻结实际实现与机器证据。
认证和代理凭据优先用服务器环境变量，不写进 runtime JSON；renderer 会递归脱敏常见凭据字段，
但这只是防误传后备措施。

## 执行顺序

1. 填写 runtime 配置，运行 `validate-config` 与 `run-order`，检查真实模型与设备可用性；按
   后者给出的 21-cell 顺序提交并记录实际执行顺序。并发调度可以改变完成顺序，但不能按结果
   取消、替换或选择 cell。
2. Materialize preflight/train/dev，运行 `audit-data`，人工查看少量 pair；缓存真实帧 latent。
3. 先以 materialize/audit 结果确认可解性、同-prefix twins、白名单和防泄漏；再用
   `preflight` 单独验证真实模型接口与一次有限 forward/backward。
4. 对配置 registry 的每个 recipe × seed 执行 `train`；同 seed Qwen recipes 必须保存并核对
   byte-identical trainable initialization receipt。如果使用本包外的适配实现，从第一次正式
   train 起就为所有 train/evaluate/freeze 命令传入同一份 `--implementation-files` 列表；不得
   到 freeze 才新增文件。参考 runner 会在训练前后重算 records、prompt 与 implementation
   identity；运行期间发生改写时不保存 checkpoint。
5. 固定运行 dev：全部 registry 执行 `evaluate-decisions`，配置登记的 `qwen_full` 三个 seed
   执行 `evaluate-episodes`；只修科学合同或工程错误，不按分数选择任何项。
6. 冻结全部 checkpoint、prompt、inference/scoring code 与 receipts；用 `freeze-registry`
   从 21 个 checkpoint 目录生成 registry，并核对 checkpoint 内部 header、正式 train 分母、
   同 seed Qwen 初始化 digest、prompt 与实际 inference/scoring 文件 digest。若使用了适配后的
   执行文件，用 `--implementation-files` 明确列出实际文件，而不是冒充默认参考文件。命令还
   必须用 `--dev-decision-labels`、`--dev-episode-labels` 和相应 result 参数读入完整 dev
   labels/rows；缺任一 cell、分母或 matched identity 都不得冻结。
   `OK` decision 必须含完整五动作分数，episode 必须含逐步动作/分数/事实 trace 结构；空壳
   `OK` 行不能被登记成 dev rehearsal PASS。
7. 此后才 materialize/audit/cache confirmation，并对完整 registry 执行直接评估；episode
   只运行登记的 `qwen_full` seed 与两种 supplied-rule 条件。恢复只补同一身份的缺失工作，
   不按预测正确性选择性重跑。
8. 用 `score` 生成 canonical score payload；confirmation 评分必须传入 frozen registry 与
   materialize 生成的 `receipts/confirmation_exposure.json`。再用 `report` 渲染唯一回传文档；
   正文和机器块必须来自同一对象。完整输入由 registry/audit/score/实际 artifact receipts
   组装为 identity、runtime、validity、checkpoint-completion、score 与 artifacts 六类 JSON；
   精确命令见 `README.zh.md`。若在正式评分前合法停止，按模板的 `EARLY_INVALID` 合同生成
   同一个 Markdown，不要另写手工 summary。

低分、恒猜、一个 seed 失败或 compact 优于 Qwen 都是需要完整报告的结果。只有配置列出的
科学有效性错误或不可恢复基础设施故障可以暂停；基础设施失败不得伪装成模型预测错误。

## 最终回传

原始 data、frames/latents、training logs、21 个 checkpoints、registry receipt、candidate
scores、decision rows、episode traces、aggregates、bootstrap payload、runtime ledger 和
canonical score payload 全部留在服务器。对每类关键工件在报告中给服务器可解析路径、
bytes、SHA-256、producer 与验证状态。

最终只传回一个文件：`STAGE2_SERVER_REPORT.md`。逐项核对
`SERVER_RETURN_TEMPLATE.zh.md`；engineering adaptations、protocol deviations 与 incidents
必须分开，确实没有时各写一条显式 `NONE`。不要手写有利结论，不要猜测缺失数字，也不要
额外回传第二份 summary Markdown。
