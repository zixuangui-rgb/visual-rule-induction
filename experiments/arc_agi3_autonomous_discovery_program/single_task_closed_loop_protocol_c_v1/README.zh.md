# SwitchDoor 单任务闭环 Protocol C v1

本目录运行冻结的 Experiment A Reader 与冻结的 Experiment B rule-conditioned predictor 的正式
两臂组合实验：`full_carry` 对 `level_reset`。

状态：**设计和机器配置已冻结，尚无 Protocol C confirmation 结果。** 测试、root audit、artifact
binding 和 scripted smoke 只表示 readiness，不是模型结果。

## 文件导航

- [`config/experiment.json`](config/experiment.json)：唯一机器科学事实源；roots、arms、seeds、
  固定分母、指标和判据只以此为准。
- [`EXPERIMENT_PROTOCOL.zh.md`](EXPERIMENT_PROTOCOL.zh.md)：人类可读科学合同与结论边界。
- [`CLAUDE.md`](CLAUDE.md)：服务器 Agent 的不可改变项和环境适配权限。
- [`config/runtime.example.json`](config/runtime.example.json)：服务器路径示例，不是科学配置。
- [`SERVER_RETURN_TEMPLATE.zh.md`](SERVER_RETURN_TEMPLATE.zh.md)：正式回传字段合同与异常回传清单；
  完整结果由 `score-c` 自动生成。
- `src/switchdoor_c/`：fresh-root registry、artifact binding、闭环 runner、scorer 与 CLI。

Protocol C 依赖相邻 `single_task_closed_loop_v1/` 的冻结 A/B 公共 API 和环境物理，但不会修改其
科学配置、checkpoint 或正式结果。同目录早期独立参考包仍不是任何事实源。

## 实验结构

```text
64 fresh canonical roots
  × same/cross mapping twins
  × Reader/predictor paired seeds 0,1,2
  -> 384 次共享真实 L1 acquisition
  -> 每次 fork 为 Full Carry / Level Reset
  -> 768 条 L2/L3 trajectories
  -> root-first paired score
```

Full Carry 在 verified belief 已知时让 conditioned predictor 产生 BFS 的 `INTERACT` successors；
Level Reset 在 L2/L3 入口只把 belief 重置为 `UNKNOWN`，并走不调用 predictor 的 public fallback。
事实日志与其他控制输入不属于处理变量；两臂共享完全相同的 L1 acquisition receipt 和 L2 起始
公开状态。

## 安装

以下只是一种本地安装方式；服务器可按 CUDA、调度器和缓存现实适配并记录：

```bash
cd /path/to/arc_agi3_autonomous_discovery_program/single_task_closed_loop_protocol_c_v1
python -m pip install -e ../single_task_closed_loop_v1/environment/three_level_switchdoor_generator_v1
python -m pip install -e '../single_task_closed_loop_v1[experiment-a,experiment-b]'
python -m pip install -e '.[reader,test]'
```

第一步不能省略：两个内部包没有发布到 PyPI，而 `pip` 不读取相邻包的 `tool.uv.sources`。也可直接
在本目录用 `uv sync --extra reader --extra test`，由当前 lock 和本地 source 映射一次解析全部依赖。

## 运行前准备

复制 runtime 示例并只填写实际服务器路径：

```bash
cp config/runtime.example.json config/runtime.json
```

runtime 文件只解析工件和环境位置。不要把 roots、arms、seed、预算、分母、scorer 或判据复制到
runtime；这些始终由 `config/experiment.json` 提供。

base model 只能用两种可验证身份：`repo@40/64位commit` 配同一 Hugging Face repo source，或本地
目录配 `sha256:<完整tree digest>`。不能只写一个不可核验的别名。`confirmation_lease_path` 必须是
run output 之外的持久共享 JSON 路径；第一次 `run-c` 原子占用后不得删除、迁移或为同一实验换路径。

冻结前必须定位并人工核对的上游证据包括：

- A confirmation freeze/receipt/rows/assays/score、training manifest、三个 adapters；
- B manifest、840 行 finite-table predictions、三个 conditioned checkpoints；
- C0 runtime binding、6 行 traces、summary、server return，且状态为
  `C0_GO_TO_PROTOCOL_C_FREEZE`。

C0 的 `runtime_bindings.json` 必须保留 handoff 登记的 `binding_payload`，并满足
`c0_binding_id = sha256(canonical_json(binding_payload))`。payload 至少直接登记
`protocol_id`、`c0_contract_sha256`、`binding_complete=true`，并绑定 frozen root/D4/run order、
runner、Reader prompt（可由已绑定 A freeze 闭合）、A/B 工件、三组 adapter/checkpoint、action order、effect adapter 与
positive-headroom query。`freeze-c` 会从原始 payload、summary 和六行 traces 重算关系，而不是只
相信三份文件里相同的自由字符串。

A/B human server return 可用于人工理解，但不是机器有效性证据，也不要作为额外 role 填入严格的
`runtime.artifacts`；该对象只能含示例列出的 12 个机器工件。C0 server return 是冻结 C0 四件套的
登记成员，因此例外地进入 runtime。

不得按修改时间猜工件；路径有歧义就停止。

## 最短正式流程

正式 CLI 与顺序固定为：

```bash
switchdoor-c audit-c
switchdoor-c freeze-c --runtime config/runtime.json --output artifacts/c_run
switchdoor-c run-c \
  --freeze artifacts/c_run/protocol_c_freeze.json \
  --output artifacts/c_run
switchdoor-c score-c \
  --freeze artifacts/c_run/protocol_c_freeze.json \
  --output artifacts/c_run
```

服务器需要显式选择设备时，只在 `run-c` 后追加 `--device ...`；这属于工程适配，不改变科学
合同。不要用旧的 `audit-config`、`audit-topology`、`audit-bindings`、`freeze`、`run` 或 `score`
子命令拼装另一条执行路径。

正式 confirmation 只允许消费一次 freeze。acquisition 与每个 arm 会立即分阶段原子落盘；恢复时
深度回放已有阶段，只在相同 `c_binding_id` 下补齐尚未完成的下一阶段并登记 incident。不得覆盖
已完成阶段、重复查询已落盘 Reader output，或只重跑模型答错的 block。

首次 `run-c` 会先对 seed 0/1/2 做**不发送语义 query**的 Reader loader/device preflight；三次都
成功后才创建外部 lease 与 consumption。若该阶段失败，可修正纯加载兼容层并在新的空输出目录重新
`freeze-c`，因为正式 confirmation 尚未被消费。lease 创建后不得改源码或模型身份；之后的恢复只
允许重放已落盘证据并执行尚未 claim 的固定下一阶段。

Reader 完成 loader/device 校验后，会在 query IPC send 紧前落盘 claim；每个 arm 也在执行前 claim。
若进程在 claim 后、stage 前中断，系统无法证明调用是否完成，因此会拒绝自动重试并报告
`INFRASTRUCTURE_INCOMPLETE`。local intent 与 output 外 persistent claim 必须成对，不要删除它们。
output 内独占锁防并发；外部 lease/journal 在**同一事前登记 lease 路径**下防复制、删 stage 后重跑。
该唯一路径必须由服务器项目登记且不可更换；代码不能替代跨路径的外部唯一性治理。
新 lease 创建前，派生 `.phases/` 必须不存在或是空的真实目录，且它与 run output 不能互为祖先。
若 ledger 出现 `CONTRACT_INVALID`，本 binding 永久禁止 confirmation；修复原因后只能从新的空输出
重新 freeze。只有最终完整 block/stage/phase 深度重放闭合的基础设施 incident 才能进入正式回传。

## 正式分母与解释

固定分母是 384 个 acquisition receipts、768 条 trajectory rows、1536 个 L2/L3 level rows；
独立统计 `n` 仍只有 64 roots。Reader 的登记结果与模型 query timeout、predictor 非法输出或 no-plan、
fallback、`NO_ACTION`、action cap 和 episode failure 都保留。predictor 运行时异常及其他未执行的
基础设施阶段必须补齐，不能伪造性能 row。
其中 TIMEOUT 必须实际达到至少 `0.99 × 120s` 的登记硬截止；更早抛出的 timeout 属于基础设施失败，
不会被写成模型结果。

主差为 `Level Reset cost - Full Carry cost`。所有条件完成后才按冻结规则解释；零效应或负效应是
正式结果，不触发换 root、加 arm 或追加实验。

正结果的总体仅限于登记的、D4 平衡且通过 model-free 正 headroom 资格化的 fresh roots；不代表
全部 canonical-topology-v2 roots 上的无条件效应。

## 正式回传

`score-c` 会从 `protocol_c_score.json`、immutable freeze、execution/confirmation receipts 与已深度
验证的 block runtime receipts 自动生成唯一正式
`PROTOCOL_C_SERVER_RETURN.zh.md`；不得人工覆盖或另算其中数值。
[`SERVER_RETURN_TEMPLATE.zh.md`](SERVER_RETURN_TEMPLATE.zh.md) 是生成字段的审查合同，也是流程在
评分前以 `CONTRACT_INVALID` 或 `INFRASTRUCTURE_INCOMPLETE` 停止时的异常回传清单。正式目录还必须
保留 `protocol_c_freeze.json`、`protocol_c_consumption.json`、
`protocol_c_execution_receipt.json`、`protocol_c_root_manifest.jsonl`、
`protocol_c_acquisitions.jsonl`、`protocol_c_trajectories.jsonl`、`blocks/`、`staging/`、
外部 `.phases/` journal、`PROTOCOL_C_SERVER_RETURN.zh.md`、logs 与 incident ledger；不要只返回截图。实际 Reader/predictor
dtype 以每个 block 中的 runtime receipt 为准，不从未接线的 runtime 偏好字段推断。
