# 代码映射与运行前核查

## 1. 使用说明

本文把科学合同映射到实现模块和测试意图。它不替代当前 checkout 的代码阅读。服务器 Claude Code 在执行前必须确认列出的模块实际存在、CLI 实际暴露对应阶段、测试确实覆盖合同；若名称变化，应更新映射文档，但不能让功能缺失。

## 2. 配置与合同

| 合同 | 文件 | 必要检查 |
|---|---|---|
| 科学协议 | `config/protocol.json` | 唯一模型、规则、数据、gates、LoRA、统计与执行顺序 |
| 协议发布锁 | `config/protocol.lock.json` | canonical/source/scientific-contract SHA-256 与 protocol identity |
| 协议 Schema | `config/protocol.schema.json` | 顶层结构合法；代码再执行强语义检查 |
| 服务器环境 | `config/server.example.json` / `server.schema.json` | 只能提供环境字段，不能覆盖科学字段 |
| Renderer | `config/renderer.json` | 448 RGB PNG、无文字、无 metadata、固定 palette |
| Rule 输出 | `config/schemas/rule_output.schema.json` | 恰好两个 enum 字段 |
| Perception 输出 | `config/schemas/perception_output.schema.json` | 位置和门状态 |
| Next-state 输出 | `config/schemas/next_state_output.schema.json` | agent、两门、terminated |
| Prompt | `prompts/*.txt` | 输入任务与 Schema，不包含标签或样例答案 |
| 官方实现依据 | `docs/09_OFFICIAL_IMPLEMENTATION_REFERENCES.zh.md` | Qwen/HF/PEFT 官方接口证据与服务器现场 gates |
| 最终核查记录 | `docs/11_FINAL_CROSSCHECK_2026-07-25.zh.md` | 本地验收证据、已修问题与服务器剩余未知项 |

## 3. 核心代码职责

| 模块 | 唯一职责 | 不应承担 |
|---|---|---|
| `protocol.py` | 加载、验证 protocol/server config、hash | 改科学默认值 |
| `contracts.py` | Enum、Position、Rule、WorldSpec、State、Episode | 模型推理 |
| `world.py` | reference transition 与 replay | renderer、模型打分 |
| `renderer.py` | 符号状态→确定性 PNG | 推断规则或隐藏标签 |
| `generator.py` | scenario group、四规则 episode、split | 模型调用 |
| `dataset.py` | public/trainer/scorer manifests 与读取权限 | 宽松 join 或 final 泄漏 |
| `audits.py` | G0–G2、可辨识、split、metadata、捷径 | 自动修复正式数据 |
| `controls.py` | Blank/Final-only/Action-shuffle/Cross-episode | 重新抽样另一批 final |
| `probes.py` | private probes 与 rule-use subset | 训练数据生成 |
| `model_backend.py` | Qwen load、request、模型资产 manifest、Processor/target lock、clean-base identity | 改模型或协议 |
| `training.py` | G5、LoRA 三 seed、loss mask、checkpoint 与完整 training-result 重算 | 读取 final 或信任 runtime 自报完成 |
| `evaluation.py` | 读取冻结 Prompt、构造 public request、执行 label-free 推理 | 读取答案或 retry |
| `scoring.py` | 严格 parse、Exact、字段、probes、selector、bootstrap | 调用模型修复答案 |
| `gate_validation.py` | 从 prepared tree 与原始 G3/G4 predictions 独立重算 G0–G4，生成/复核 attestation | 信任手写 PASS、计数或分母 |
| `artifacts.py` | 原子写入、hash、signature、receipt | 覆盖 completed stage |
| `orchestrator.py` | 严格状态机、pre-import release/source 验证、adapter handler 合同与 orphan-state 恢复 | 猜测服务器或跳 gate |
| `reference_adapter.py` | 12 stage 标准实现、科学流程接线和默认单进程 runtime | 自行提交 Slurm、猜测 CUDA 安装或改协议 |
| `reporting.py` | 机器结果→报告 | 隐藏失败或最好 seed cherry-pick |
| `cli.py` / `__main__.py` | validate/preflight/prepare/audit/build-gate/freeze/locks/evaluate/select/run-phase/resolve | 复制另一套科学逻辑 |

如果最终实现合并了部分模块，只要职责和测试仍完整即可；服务器环境未知不要求机械遵守文件拆分。

## 4. 必须有的跨合同测试

### 4.1 Protocol ↔ world

- C0–C3 两字段与 `RuleConfig` 完全一致；
- grid=7；
- actions 完全一致；
- `INTERACT` 只作用于脚下；
- 墙、边界、关闭门移动 no-op；
- 初始两门关闭；
- 静态对象跨类型两两不重叠；
- 正式诊断路径避门和 goal、不终止；
- history 为 5 或 7 个动作；
- 四规则 final public state 和 final PNG hash 一致。

`protocol.json` 是机器真值源，`world.py` 是执行语义；不一致必须失败，不能选择其中一个继续。

### 4.2 Generation

- 每 group 恰好四配置；
- 4/64/16/32 group；
- 100% history 唯一可辨识；
- 任一 episode 失败拒绝 whole group；
- same seed 生成相同 state/PNG/manifests；
- opaque ID 不含标签；
- split disjoint keys 不交叉。

### 4.3 Data boundary

- public 只含 opaque episode ID、frame paths、actions；
- train/dev label 可被 trainer 读取；
- final label 不可被 trainer 读取；
- scorer 可关联 private record；
- RGB request 不含 private 字段；
- PNG 无 metadata；
- 文件路径无 C0–C3 或规则名。

### 4.4 Controls/probes

- Action-shuffle 非恒等且至少两个 slot 改变；
- Cross-episode group derangement、一对一、donor 规则不同；
- 每 episode 20 probes；
- 每个 probe 的 `world_spec + before_state + action` signature 与该 episode
  可见 history 完全不相交且 panel 内不重复；
- 四规则 behavior signature 两两不同；
- rule-use 16 条来自 16 group、每配置 4；
- rule-use transition 使用同一 signature 定义且与各自 history 不相交；
- Wrong-one-field 在对应 probe 上确实改变 next state。

### 4.5 Model/training

- Stage A trainable=0、adapter=0；
- adapter smoke 无 optimizer；
- adapter smoke 使用独立子解释器并记录 child PID/return code；
- target discovery 排除 vision/connector/embed/head；
- Processor 与模型同 revision，chat template/generation prompt 固定，图片 chronological；
- Processor 前不 resize，padding longest、packing false、truncation fail-closed；
- 最大 8 action/9 frame BF16 compatibility smoke；
- 32 个 G3 fixture 均为 agent-on-switch：红/蓝各 16，四门状态平衡；
- G3/G4 只接受精确 revision 的 clean HF base identity；
- stable environment lock 在 compatibility、G3/G4、freeze 和 formal 模型
  路径现场复核；
- 模型资产在 lock 建立后、G3/G4、freeze 与 formal 入口重哈希；
- loss mask 只覆盖 assistant JSON；
- effective batch=16；
- PEFT 创建/重载均显式禁用 adapter dtype autocast；所有 trainable LoRA
  tensor 与协议一致为 BF16；
- optimizer=adamw_torch、betas=(0.9,0.999)、epsilon=1e-8、linear scheduler；
- 每 seed world_size=1，按 scenario group block shuffle，组内 C0–C3；
- G5 保存重载一致；
- G5/Stage B 的 eval schedule、data order、optimizer、checkpoint state、
  training result 与 dev selector 全量重算；
- 三 seed 同 base/target/config；
- dev-only checkpoint selector；
- formal retry=0。

### 4.6 Statistics/artifacts

- Rule parse fail 计 0；
- private probe parse fail 的 20 项全 0；
- group 内先平均；
- bootstrap 重采样 group，10,000 次、固定 seed；
- Action-shuffle 不进入 15pp 强负对照硬门；
- receipt 原子完成；
- signature 不同拒绝 resume；
- completed stage 不可覆盖。
- receipt 提交窗口的唯一 next-stage orphan state 可审计归档后恢复，其他
  snapshot 分歧 fail closed；
- formal 在 import adapter 以前重验 release、当前 checkout 与全部 helper
  source paths/hashes；
- report 只能使用 release 绑定的 preparation root 和 receipts。

## 5. 本地交接验收与服务器重验

截至 2026-07-25，当前开发机代码快照已经完成：

- [x] 130/130 项 `unittest` 通过；
- [x] `gate_validation.py` 会从底层 evidence 重算 G0–G4，伪 PASS、篡改
  prediction、错误分母和 evidence 替换测试会失败；
- [x] `reference_adapter.py` 覆盖协议中的全部 12 个 stage；
- [x] 正式规模 prepared tree 独立生成两次，均为 116 group、464 episode、
  32 perception fixture；
- [x] 两次 semantic SHA-256 均为
  `a6902c4b47a4b988bc8776a846c8f4e1658a28ce0793392bd1042abf67ee1b8e`；
- [x] 两次 artifact manifest SHA-256 均为
  `c621bcff2931447183a1c78998ade62de5e2b9098c80c8602830ebd6748555da`。

这些是代码与确定性数据生成的本地验收，不是 Qwen 结果。服务器仍须对收到的
checkout 重新运行全部测试、正式数据生成、prepared audit 和现场 model gates；
源码变化后不能沿用上述 hash 作为新 release 证据。

当前测试目录应至少覆盖以下模块：

```text
test_world_and_generation.py
test_dataset_prepare.py
test_final_run_order.py
test_controls.py
test_renderer_and_probes.py
test_protocol_and_server_config.py
test_lora_precision_contract.py
test_model_asset_contracts.py
test_parser_perception_and_empty_history.py
test_training_order_and_rule_use.py
test_scoring_and_privacy.py
test_statistics_and_selection.py
test_artifacts_and_orchestration.py
test_gate_validation.py
test_gate_cli_integration.py
test_reference_adapter.py
```

## 6. 运行前 checklist：源码与测试

- [ ] 当前服务器 checkout 的 freeze 会从 evidence 独立重算 G0–G4，而非
  信任 attested counts；
- [ ] 所有 Python 文件可 import/compile；
- [ ] protocol 和 server Schema 检查通过；
- [ ] 所有 unit tests 通过；
- [ ] mini pipeline 从生成到报告通过；
- [ ] fake backend 不读取 private truth；
- [ ] 文档中的数字与 protocol 一致；
- [ ] 仓内 `docs/PROVENANCE_AND_DECISIONS.zh.md` 的相对路径与逐字节
  SHA-256 和 protocol 的 provenance 相符；
- [ ] 运行代码不读取原始会议纪要或早期计划；
- [ ] 没有未审批的科学字段硬编码；
- [ ] Git commit 和 dirty 状态已记录为 run 审计元数据（若可得）；
- [ ] release 将绑定实际科学源码逐文件 hash；tests 只作验收证据；
- [ ] 当前代码没有引入 JEPA/DINO/EM。

## 7. 运行前 checklist：服务器

- [ ] `server.local.json` 所有 CHECK_REQUIRED 已替换；
- [ ] 已完整阅读 `docs/10_REFERENCE_ADAPTER.zh.md`；
- [ ] 默认使用 `switchdoor_mvp.reference_adapter:build_handlers`；
- [ ] 若存在环境 wrapper，其入口和全部 helper 源文件将纳入 release；
- [ ] formal CLI 能在 import adapter/factory 以前重验全部执行源码；
- [ ] Python/Torch/CUDA/driver/GPU 已记录；
- [ ] stable environment lock 已保存，动态 node/GPU ID 与计算语义字段已分离；
- [ ] BF16 forward 通过；
- [ ] 模型 ID/revision/hash 通过；
- [ ] `model_asset_manifest.json` 与服务器实际 cache 全文件重验通过；
- [ ] Processor/chat template/image 参数保存；
- [ ] 单图、多图、交错图片动作通过；
- [ ] 8 action/9 frame 最大输入 BF16 smoke 通过，`image_grid_thw` 恰有
  9 行而不是仅有非空 pixels；
- [ ] non-thinking 严格 JSON 通过；
- [ ] 一次性 adapter smoke 进程已销毁；
- [ ] 磁盘与权限足够；
- [ ] preparation 网络策略明确；
- [ ] formal offline 通过；
- [ ] compatibility 后在非 final 最大输入上完成 20 次 frozen inference
  计时；未把 preflight PASS 当成 benchmark；
- [ ] 未在 Stage A 前为估时执行 LoRA optimizer；训练 `T50` 只从 Stage A
  后正式 G5 的前 50 step 取得。

## 8. Freeze 前 checklist

- [ ] G0–G4 全通过；
- [ ] G3/G4 backend evidence 是精确 revision 的 clean HF base，无 adapter、
  trainable 参数或 LoRA tensor；
- [ ] attestation 由 `build-gate-attestation`/reference adapter 从 evidence
  生成，未手工填写 PASS 或计数；
- [ ] 数据数量与四配置平衡；
- [ ] 所有 history 唯一可辨识；
- [ ] 四规则 final public state/PNG hash 一致；
- [ ] split/leakage audit 通过；
- [ ] renderer、Prompt、Schema 冻结；
- [ ] final manifest 冻结；
- [ ] controls donor maps 冻结；
- [ ] probes/subset 冻结；
- [ ] G2 落盘重算确认 private-probe overlap=0、duplicate=0、rule-use
  overlap=0；
- [ ] LoRA target 精确列表冻结；
- [ ] LoRA 配方、三个 seed、selector 冻结；
- [ ] metrics/bootstrap/threshold 冻结；
- [ ] run order 冻结；
- [ ] release signature 生成并只读。
- [ ] environment lock、maximum-history compatibility report 和
  preparation-phase binding 已进入 source records；
- [ ] environment lock 与模型资产已在 freeze 前现场复核；若修复曾改变
  environment lock，已用新 deviation ID/server hash 从 preflight 新开
  preparation，而非 resume 旧 phase；

## 9. Stage A 前 checklist

- [ ] 从磁盘干净加载 base；
- [ ] trainable 参数为 0；
- [ ] adapter module 为 0；
- [ ] 无 optimizer；
- [ ] 固定解码；
- [ ] request 权限只包含 public；
- [ ] retry=0；
- [ ] raw request/response 输出路径可写；
- [ ] completed stage overwrite 被禁止。

## 10. Stage B 前 checklist

- [ ] Stage A receipt 已完成且早于任何 optimizer step；
- [ ] G5 16/16 in-memory；
- [ ] G5 16/16 reload；
- [ ] G5 16 条来自 4 个完整 scenario group；
- [ ] G0–G4 仍有效；
- [ ] trainer 只读 train/dev；
- [ ] 三 seed 独立初始化；
- [ ] 每 seed trainable contract 逐 tensor 证明 LoRA BF16，无 FP32/FP16
  upcast；
- [ ] 每 seed 只由 dev 选 checkpoint；
- [ ] `selected_checkpoints_manifest.json` 精确绑定三 seed、training results、adapter trees 和 target lock；
- [ ] G5/三 seed 的完整 eval steps、group-block order、optimizer、
  checkpoint states、serialized results 与 selector 已由仓库代码独立重算；
- [ ] final 未被训练/选择进程读取。

## 11. 报告前 checklist

- [ ] frozen 与每个 LoRA seed 的 128 条固定分母；
- [ ] 六条件结果齐全；
- [ ] 全部 parse failure 保留；
- [ ] private probes 固定分母；
- [ ] 正式 QC 为 464 episode / 9,280 probes，private overlap=0、
  duplicate=0；
- [ ] rule-use 16 subset 完整；当前 formal release 不允许延期或删减；
- [ ] rule-use history overlap=0；
- [ ] group-level paired bootstrap 可复算；
- [ ] 三 seed 全报；
- [ ] Action-shuffle 只作诊断、不进 15pp 强负对照门；
- [ ] environment/scientific deviations 分开；
- [ ] 结论不越过 scope；
- [ ] raw artifacts、hashes、receipts 完整。
