# 服务器 Claude Code 执行交接

先完整阅读 `EXPERIMENT_PROTOCOL.zh.md` 与 `config/experiment.json`。前者是人类科学协议，
后者是机器科学事实源。`README.zh.md` 只负责导航，`SERVER_RETURN_TEMPLATE.zh.md` 只定义唯一
回传结构；它们不授权改变实验。

## 任务

只读继承 Stage 1B-v1 的 frozen adapted five-reader ensemble、五个 temperature、V-JEPA/T7 与
Stage 1A downstream，完成本包注册的 model-free preflight、非证据 dry-run、fresh confirmation、
belief cache、CPU replay、root-first scoring 和唯一 Markdown 回传。

本实验的 reader 不接收 prior。实验比较的是：把仅由 factual history 得到的 reader output
放到 planner 的 L2 initial-belief 位置后，与 exact 和 level-reset 行为有何差异。不要把它描述成
reader 在内部读取、比较或显式修正 prior。

## 必须先绑定的继承工件

根据服务器实际路径找到 v1 freeze receipt、五个 adapted checkpoint、五个 V3.3 checkpoint
以及相应 calibration identity。可以迁移路径，但必须逐项验证内容身份，并生成新的 v2
adoption receipt。v1 freeze receipt 已被 v1 confirmation 消耗，只能读取，绝不能再次 open、
改写或冒充 v2 receipt。

若 v1 唯一 server-return Markdown 可用，从其末尾 canonical JSON 核验注册的 core evidence
anchor 并绑定文件 SHA。若该 evidence anchor 无法核验，但 reader artifact lineage 本身完整，
仍可运行 v2；即使 v2 全部通过，最终也只能使用协议注册的 parent-core-unverified 状态，不能
授权 live。不得凭截图、人工抄数或回忆把它改成 verified。
最终 `score-confirmation` 必须通过 `--v1-server-return` 再读这个原文，重做完整 core
校验并与 adoption 中的摘要逐字段一致；单独的 adoption 摘要不足以授权 live。

## 不可静默改变

- 唯一研究问题、claim boundary 与 reader 不接收 prior 的输入语义；
- fixed generator、split seed/分母、36-cell blocking、四格条件与所有 root 全纳入规则；
- 不允许 per-root headroom、history 状态或 reader-output 筛选、删除、补样或重抽；
- preflight learned-model calls 必须为零，dry-run 必须保持非证据；
- fresh confirmation 的一次暴露、root/orbit 隔离和固定分母；
- v1 adapted checkpoint、seed 映射、temperature、ensemble、V-JEPA/T7 与 Stage 1A downstream；
- model-visible 字段白名单、forbidden fields、P2/P3 语义和 no-writeback；
- target twins 在首次 factual target-dependent feedback 前的 action/RGB/prefix identity；
- 全部 registered replay arms、derived diagnostics、相同 L2 snapshot/cap/scorer；
- condition weighting、主 estimand、root-first bootstrap、阈值、状态优先级和 live gate；
- 不论 reader 表现如何，都保留失败并完成 assay 有效时的全部注册 arms。

若任一变化会改变上述内容，先判断它是否仍回答同一科学问题。若会改变，记录为 protocol
deviation；不要静默修补后继续使用本 protocol ID。

## 可以按服务器环境适配

- Python、CUDA、PyTorch、V-JEPA loader API 与兼容依赖版本；
- 单卡或多卡、batch/microbatch、mixed precision、attention backend 与并发；
- checkpoint 路径迁移、cache/data/artifact/log 路径与压缩格式；
- Slurm、容器、scheduler、worker、分片、断点恢复和等价性能优化；
- 为解决真实兼容问题添加的薄 adapter，只要模型状态、输入输出语义和数值比较不变。

不要求 clean Git、固定绝对路径、特定 GPU、单卡、固定 cache 位置或无风险价值的全文件
manifest。环境适配、protocol deviation 和 incident 必须分开记录。

## 执行纪律

1. 运行 config validation，建立只读 reader adoption receipt。
2. 先执行完整 model-free preflight。不得加载 V-JEPA、T7 或 reader；不得按任何 preflight
   root 的行为决定纳入与否。首次验证时必须由冻结 Stage 1A 精确重放 raw branch
   rows，而不是只重算 certificate 里的汇总数字。
3. preflight 通过后，只运行一次 dry-run；它只用于 loader、吞吐、显存、缓存和 trace 核验，
   不能改科学项。
4. 冻结当前 lineage、generator 与 scorer identity，随后一次性生成 confirmation。
5. 在正式 learned inference 前先跑 confirmation model-free assay。若协议判为无 headroom，
   直接生成注册终态报告；不要编码图像、补样或降低阈值。若 assay 通过，先将每条
   history 从冻结 Stage 1A trace 和 V3.3 renderer 精确重建一次，再允许正式 reader 调用。
6. assay 有效时按唯一 frame 缓存 V-JEPA/T7，并按注册 view 缓存五 seed belief；推理前后验证
   frozen state 未变化。
7. 从 belief cache 做全部 CPU replay。poor reader performance、恒猜或 shortcut 打平都不能
   取消余下 arms。
8. scorer 核验固定网格、receipts、symbolic replay 和 root-first aggregation，生成 canonical
   score，再由 renderer 生成唯一 Markdown。

基础设施故障不等同模型错误。优先在相同工件身份下恢复；无法恢复时如实报告 incomplete，
不要伪装成科学阴性。只有协议允许的 assay-validity failure 可以在 learned-model inference 前
停止。

冻结 reader 在合法单行输入上的非有限或 malformed 输出属于模型结果：若模型已返回值则保留
安全 raw 表示，belief-cache status 用 `MODEL_FAILURE`、科学 category 用
`MODEL_OUTPUT_FAILURE`；按 config 的 history-level 保守 failure policy 计 shared-cap failure 与
intent mismatch，不删 root、不补样。OOM、SQLite/cache corruption、loader/checkpoint identity、
全局 numeric implementation 或 scorer 故障不得被 catch 后降级成模型结果。
最终同时计算两个注册的 orthogonal limitation flags，不能把它们省略或改成资格门。
若首个失败来自 P2、tail、key-mask 或 last-WIN 等非 main prediction，history-level 保守策略
虽会将 main row 一并记为失败，但 main 能力此时必须写为不可独立评价并得到
`VALID_INCONCLUSIVE`；不得写成 frozen reader 的明确阴性。

## 最终回传

原始 roots、histories、frames、T7 logit cache、belief cache、per-seed probabilities、replay
rows/traces、root aggregates、bootstrap、runtime ledger、canonical score 和 receipts 全部留在
服务器。

最终只返回 `STAGE_01B_REPLAY_V2_SERVER_RETURN.zh.md`。必须由 renderer 生成，正文和末尾 JSON
同源；缺失内容写明原因，不能猜测或手工填写有利结论。确实没有 adaptation、deviation 或
incident 时，各保留一条显式 `NONE` 记录。
其中无 protocol deviation 只接受单条
`{"deviation_id":"NONE","description":"No protocol deviation recorded."}`。任何其他
`NONE` 写法都按真实偏差处理，不得在 description 中隐藏改动。
