# Stage 7 服务器 Agent 执行合同

## 任务

完整执行 Stage 7：在 true-rule-only development 中训练并比较登记的连续 JEPA repair recipes，冻结唯一
selection lock，再在未见过的 L2/L3 topology roots 上运行 concurrent baseline、selected-true 与
selected-wrong 三臂，完成服务器内部重放与评分，最终只转达有限 capsules。任何性能结果都不得触发提前
停止。

开始前完整阅读工作区 `EXPERIMENT_DESIGN_AND_HANDOFF_PRINCIPLES.zh.md`、本目录协议、机器配置、README
和结果胶囊合同。`config/experiment.json` 是机器科学事实的唯一来源；runtime 只能绑定真实服务器环境。

## 不可自行改变的科学项

- 唯一问题、纳入/排除范围与声明边界；本阶段不得加载 Qwen、LoRA、Reader 或 belief；
- historical training、exposed development、post-selection unseen-topology confirmation 的身份、角色与严格隔离；
- training/dev roots、confirmation wall-mutation generator、D4 policy、mapping twins、lineages、seeds 和全部固定分母；
- 每个非终止真实 L2/L3 状态都运行统一的五动作一步 JEPA interface，不使用 public-geometry router；
- 冻结 V-JEPA；P-old/V2 binding；P-cont/V-cost warm start、训练数据、loss、预算和 final-checkpoint policy；
  每个 job 的 `order_seed` 同时控制初始化/抽样/全部训练随机性；locked V-cost 所需的 auxiliary P-cont job
  不得漏掉或误部署；每个 training job 必须在独立 worker process 入口按该 seed 初始化，不能在同一进程
  用线程并行随机训练；
- 完整 `P-old/P-cont × V2/V-cost × stateless/G-guard` 开发析因及精确 selection 排序；
- confirmation 必须晚于 selection lock；三臂定义；selected-true/wrong 共享 checkpoint stack；
- true/wrong typed rule 注入、推理 allowlist、no recursive latent rollout 与 guard 的 real-history-only 防火墙；
- endpoint、cap、root-first averaging/bootstrap、qualification 与唯一 result-state precedence；
- L2 即使达 cap 也必须经登记 reset 继续 L3；完成关计实际 actions、失败关计 cap，两关相加；model
  output failure 固定 fallback 到 action index 0；
- 每个 formal key 在首次 model call 前 claim、唯一 first-final、恢复复用已有 final、每臂独立 engine clone；
  aggregate row 不可信，必须从 raw steps 对 exact environment 重放重算；
- invalid/fallback/cap/failure 留在固定分母；不得挑 seed、挑 root、换 recipe 或重跑低分 key；
- raw server data 不回传，只生成登记有限 capsules。

改变任一项都必须停止并记录 scientific deviation，建立新协议；不能静默沿用 v1。

## 可以按服务器环境调整

- Python、PyTorch、CUDA、V-JEPA 的兼容版本和等价加载 API；
- CPU/单卡/多卡、容器、Slurm、跨进程 job arrays、编码批大小、训练 microbatch、gradient
  accumulation 和数据并行；可调整 microbatch 与 accumulation 的组合，但每次 optimizer
  update 的 effective examples 必须固定为 128；
- cache、log、artifact、durable state 的绝对路径；
- 不改变模型输入、更新次数、随机 schedule、首次输出、分母或评分的性能优化；
- 同一 freeze 下对从未 claim 的工作 key 做基础设施恢复。

不要求 clean Git、指定 GPU 型号、单卡、固定服务器目录或特定 framework-internal tensor 名称。所有适配
写入 execution receipt；只有适配改变科学比较时才停止。

## 服务器必须提供给 runtime 的绑定

按 `config/runtime.example.json` 填写并复算：Stage 4B qualified capsule、freeze、selection lock、V-JEPA
identity、登记 P0/V2 base checkpoint 与 training receipt；Stage 6 capsule、score、freeze、root manifest、
schedule、execution/trajectory receipts 和只读 trajectory root；environment registry、exact-solver receipt
与历史 exclusion union。

Stage 6 capsule 的 result state 和两项 upstream canonical config digests 必须符合 scientific config。Runtime
路径本身不是科学身份；content digest/receipt 才是。不得提供 Qwen、prompt 或 adapter 作为本轮依赖。

## 固定执行顺序

1. 解析 runtime，绑定 upstream identities，并生成 scientific freeze 与 execution receipt；
2. 先用 `manifest --kind historical-exclusion-union` 从 Stage 4B prior/fresh、Stage 5 formal/bridge 与
   Stage 6 subset 重建 L2=25、L3=676 的完整历史 canonical orbit union；runtime 文件必须逐项相等。随后
   只重算 historical-training 与 exposed-development selectors、排除集、可解性、mapping-twin symmetry、
   D4、lineages、recipes 和 development roster；confirmation 此时只核对生成器合同与登记数量，禁止
   运行生成器或物化 topology；
3. 对 Stage 6 只读日志生成一次 bounded diagnostic，不增加模型调用且不改变 factor grid；
4. 枚举 historical training state graph，生成 exact offline labels，缓存冻结 V-JEPA latents；
5. 每个 job 在独立 worker process 入口调用 `seed_isolated_training_process(order_seed)`；用
   `TrainingJobJournal`（或等价 create-once 适配）先写 claim，再按已锁定 schedule 与私有
   materialization manifest 逐批核对 row ID、标签和 tensor 内容，训练 development P-cont jobs 和依赖它们的
   V-cost jobs；receipt 绑定严格 warm start、P0 residual scale、producer identities、training execution 与唯一
   first-final checkpoint；必须用 `write_registered_final_checkpoint` 或等价适配 create-once 保存，并用
   `validate_registered_final_checkpoint_file` 重新加载实际文件，交叉核对 checkpoint bytes、登记参数
   key/shape/dtype/layout schema、有限 final state、residual scale 与 execution final-state digest，不能只
   信任调用方给出的两个 digest；
6. 用 `TrajectoryJournal`（或等价 create-once 适配）先写 claim，再完整运行八个 development cells，保存
   每个 formal key 的首次 trajectory；每步保存可重算五动作原生排序的完整 decision receipt；
7. 对 development 做逐步物理 exact replay，核对固定分母、endpoint、checkpoint stack、firewall、first-final
   receipts 与 incident counts，再评分；selection lock 必须同时绑定 scientific freeze、development checkpoint
   stack manifest、development execution audit 与其 bounded source receipt；
8. 在 lock 后严格按 lock-bound job manifest 运行预留 confirmation training recipes；若 selected readout 是
   V-cost，先完成其三源输入所需的 auxiliary P-cont jobs；不得使用 confirmation roots 训练；
9. 只有此时才运行登记的墙体变异生成器，分别产生并审计 64 个历史未见的 L2 与 L3 canonical D4
   orbits，按登记 index 配对并物化 confirmation roots；
10. 完整运行三臂 confirmation；按 lock 精确传入 0/3/6 份 training receipts（零份时不要伪造占位 receipt）；
    逐步物理 exact replay 必须同时输出 audit 与 bounded source receipt；formal
    score 必须接收完整 freeze、两份 execution artifacts 和显式 incident counts，随后生成 bounded capsules。

第 3 步必须通过 `switchdoor-stage7 stage6-diagnostic --trajectories ... --source-score ... --output ...`
生成；输入必须是完整 1536 条 Stage 6 raw trajectories 和当时实际 formal score 文件，不得用截图、抽样或
手工 aggregate 替代。

如果实际 CLI 将第 8、9 步都置于 lock 后，可按工程依赖交换其先后；任何 confirmation root 内容都不得
进入 training 或 checkpoint selection。

## 失败与恢复

Model output 非有限、fallback、no-op、self-loop、短循环、cap、零完成、primary 非正、CI 跨零或
wrong-rule 无差异都是模型 outcome，必须保留并继续完整 roster。OOM、进程崩溃、文件缺失或从未产生
登记 key 是 infrastructure incident；修复后只补从未 final 的 key。

在一次可能含随机性的训练/推理工作开始前先持久化 claim；finalized key 只能原样复用。Claim 存在而
first final 无法确定时，报告 unresolved incident，禁止重新采样。不要手工拼 score、selection lock 或
capsule，不用截图替代 scorer 输出。

不得只把 freeze 内的 digest 文本传给 scorer；CLI `score` 读取完整 freeze JSON。Development capsule 必须
再次验证 development audit/source receipt；valid confirmation capsule 也必须再次验证 confirmation source
receipt。Invalid score/capsule 可按闭集 reason code 走最小合同，不能夹带部分性能。

## 最终只转达

1. CLI/scorer 生成并通过 schema 的 development capsule；
2. selection-lock SHA-256；
3. CLI/scorer 生成并通过 schema 的 confirmation capsule及其 SHA-256；
4. 一句实际运行环境摘要；
5. scientific deviation、resolved/unresolved infrastructure incident 数量；
6. confirmation capsule 的唯一 result state。

不要回传 root/source identities、RGB、state graph、event/action traces、latents、logits、checkpoint/path、
training logs、bootstrap draws 或最好案例。服务器政策不允许复制 JSON 时，只逐字段转达同一 bounded
内容，不添加手写更强结论。
