# Stage 7P 服务器 RuntimeAdapter 与执行手册

本包不猜测服务器 CUDA、checkpoint 路径或模型加载 API。CLI 只构造/验证 artifacts、精确重放 raw
traces、做 selection 和 scoring；它不会加载真实模型，也没有 `run-screen`、`run-selection` 或
`run-confirmation` 命令。服务器 Agent 必须实现一个小型 `RuntimeAdapter` 和两个 driver，并保持本页
的科学边界。

## 1. 模型接口

服务器代码实现 `switchdoor_stage7p.runner.RuntimeAdapter`：

```python
class RuntimeAdapter:
    def load_frozen_mean4_stack(self, base_family_id: str) -> FrozenMean4Stack: ...


class FrozenMean4Stack:
    @property
    def identity(self) -> LoadedStackIdentity: ...

    def encode_rgb(self, rgb: bytes) -> RuntimeLatent: ...

    def evaluate_prefix(
        self,
        current_real_latent: RuntimeLatent,
        sequence: tuple[int, ...],
        typed_rule: int,
    ) -> RuntimeNode: ...

    def readout_members(
        self,
        real_latent: RuntimeLatent,
        typed_rule: int,
    ) -> tuple[float, float, float, float]: ...
```

`RuntimeLatent(handle, audit_array)` 的 `handle` 可是任意 accelerator object；`audit_array` 必须是同一
latent 的 finite CPU NumPy view。`RuntimeNode` 返回 predicted latent 和按 `s0,s1,s2,s3` 固定顺序的
四个 finite V-cost scalars。

`LoadedStackIdentity` 必须来自**实际加载**的 frozen tensors/checkpoint，包含 source revision、encoder
checkpoint SHA、P0 model-state SHA、residual scale、四个 V-cost state SHA，并声明 `eval_mode=true`、
`gradients_disabled=true`。Core 会与 model manifest 逐项比较；adapter 自报一个不同模型的名称不能
通过。

adapter 可以适配 device、batch、cache、worker 和兼容 API，但它：

- 不接收 planner method、row/root、world state、exact cost 或 oracle shortest plan；
- 不进行搜索、guard、动作选择、环境 step、在线状态更新或评分；
- 不训练，不改参数，不按请求或方法切换 checkpoint；
- 对 OOM、I/O、进程/设备故障抛出 `InfrastructureError`，不能伪装成模型输出失败。

## 2. Core EpisodeRunner 的所有权

S1/S2 必须使用 `switchdoor_stage7p.runner.EpisodeRunner`。Core 拥有 artifact cross-binding、exact
environment、RGB rendering、typed rule、private oracle cap、registered planner/seed/node budget、
common real-history guard、online feedback state、action-0 fallback、真实 action execution 和 v2 decision
receipt。adapter 只完成上节四个模型运算。

每个 phase 创建一个 `EpisodeRunner`，并使用其登记顺序迭代器：

```python
runner = EpisodeRunner(
    roster=roster,
    root_manifest=roots,
    exclusion_union=exclusions,
    model_manifest=model_manifest,
    runtime=server_runtime,
    phase=phase,
    shortlist_lock=shortlist_lock,
    selection_lock=selection_lock_if_confirmation,
    selection_exclusion_union=(selection_exclusions if phase == "confirmation" else None),
    selection_root_manifest=(selection_roots if phase == "confirmation" else None),
)
traces = list(runner.iter_registered_traces())
```

这里 `selection_exclusions` 和 `selection_roots` 分别是 S0/S1 使用的 selection exclusion union 与
selection root manifest；S2 必须传入二者以证明 fresh-root 隔离，S1 则传 `None`。不要用 confirmation
exclusion 或 confirmation roots 代替。

该 iterator 按每个 block 的 `order_within_block` 执行。若服务器并行不同 blocks 或做断点恢复，调度必须
保持同一 block 的登记顺序，并最终得到 roster 中每个 `row_id` 恰好一条 trace 的 strict JSON array。
不要丢弃 model-output failure，不要在多个成功重复中选优。工程恢复可以适配，但必须记录且仍保持每
row 唯一；未解决的 interruption 不能进入正常 score。

## 3. S0 离线宽筛 driver

S0 没有现成 CLI driver，但环境、renderer、private label firewall、缓存和 planner 循环已经由 core
`switchdoor_stage7p.runner.OfflineScreenRunner` 实现。服务器 driver 只需传入 artifacts 和同一个
`RuntimeAdapter`：

```python
screen = OfflineScreenRunner(
    snapshot_manifest=snapshot_manifest,
    root_manifest=selection_roots,
    selection_exclusion_union=selection_exclusions,
    model_manifest=model_manifest,
    runtime=server_runtime,
)
screen_rows = []
screen_receipts = []
for batch in screen.iter_registered_batches():
    screen_rows.extend(batch.screen_rows)
    screen_receipts.append(batch.screen_receipt)
```

必须满足：

- 不要绕过或复制 core `OfflineScreenRunner`/`run_snapshot_methods`；同一 snapshot 的所有方法共享一个
  execution-only physical cache，但每个方法独立计算 logical node budget；
- planner 只能看到公开 snapshot identity、当前真实输入和模型输出；
- `exact_action_costs` 由 core 保持 scorer-private，只在 planner 完成后计算 regret，不得进入 adapter、
  cache key、模型输入或任何搜索分支；
- 每个 batch 来自一次 snapshot 执行，同时给出 15 rows 与一个 shared-node receipt；不要为两个文件分别
  重跑 S0；
- 输出完整 30,720-row `screen_rows.json` 和 2,048-row `screen_receipts.json` strict JSON arrays，不得按
  表现漏行或重跑选优。

每个 receipt 记录实际 `c0` loaded-stack identity、current real latent SHA，以及共享物理 cache 中所有成功
prefix 的有序 sequence、predicted-latent SHA 和四个 V-cost member values。它不含 world state 或 exact
action costs；缺失 prefix 表示该共享 cache 已固定的模型输出失败。正式 validator 会从 registry 重跑全部
九个方法/15 rows，要求成功物理请求的顺序与 registry 完全一致，再用 private snapshot labels 核分。

服务器仍需自行完成真实 frozen stack 的加载、批处理/缓存接线和 JSON 持久化；这不是修改 core planner
或科学设计的授权。

## 4. 完整命令顺序

以下路径只是占位符，服务器可更换。`STATE`/`PRIVATE` 的内容都留在服务器，`RETURN` 最后只放通过
验证的 capsule。所有 `--output` 是 create-once；应使用新的空工作目录。

### 4.1 模型与 S0/S1 development selection

```bash
switchdoor-stage7p audit-config
switchdoor-stage7p smoke

switchdoor-stage7p build-model-manifest \
  --stage7b-model-roster-lock /SERVER/STAGE7B/model_roster_lock.json \
  --output /SERVER/STAGE7P/STATE/model_manifest.json

switchdoor-stage7p build-selection-exclusion \
  --stage7b-exclusion-union /SERVER/STAGE7B/historical_exclusion_union.json \
  --stage7b-root-manifest /SERVER/STAGE7B/confirmation_root_manifest.json \
  --stage7b-model-roster-lock /SERVER/STAGE7B/model_roster_lock.json \
  --model-manifest /SERVER/STAGE7P/STATE/model_manifest.json \
  --output /SERVER/STAGE7P/STATE/selection_exclusion_union.json

switchdoor-stage7p build-roots \
  --phase selection \
  --exclusion-union /SERVER/STAGE7P/STATE/selection_exclusion_union.json \
  --output /SERVER/STAGE7P/PRIVATE/selection_root_manifest.json

switchdoor-stage7p build-snapshots \
  --selection-root-manifest /SERVER/STAGE7P/PRIVATE/selection_root_manifest.json \
  --selection-exclusion-union /SERVER/STAGE7P/STATE/selection_exclusion_union.json \
  --output /SERVER/STAGE7P/PRIVATE/snapshot_manifest.json
```

此时运行服务器 S0 driver，一次遍历生成 `/SERVER/STAGE7P/PRIVATE/screen_rows.json` 和
`/SERVER/STAGE7P/PRIVATE/screen_receipts.json`，然后：

```bash
switchdoor-stage7p build-shortlist \
  --screen-rows /SERVER/STAGE7P/PRIVATE/screen_rows.json \
  --screen-receipts /SERVER/STAGE7P/PRIVATE/screen_receipts.json \
  --snapshot-manifest /SERVER/STAGE7P/PRIVATE/snapshot_manifest.json \
  --selection-root-manifest /SERVER/STAGE7P/PRIVATE/selection_root_manifest.json \
  --model-manifest /SERVER/STAGE7P/STATE/model_manifest.json \
  --output /SERVER/STAGE7P/STATE/shortlist_lock.json

switchdoor-stage7p build-roster \
  --phase selection \
  --root-manifest /SERVER/STAGE7P/PRIVATE/selection_root_manifest.json \
  --exclusion-union /SERVER/STAGE7P/STATE/selection_exclusion_union.json \
  --model-manifest /SERVER/STAGE7P/STATE/model_manifest.json \
  --shortlist-lock /SERVER/STAGE7P/STATE/shortlist_lock.json \
  --screen-rows /SERVER/STAGE7P/PRIVATE/screen_rows.json \
  --screen-receipts /SERVER/STAGE7P/PRIVATE/screen_receipts.json \
  --snapshot-manifest /SERVER/STAGE7P/PRIVATE/snapshot_manifest.json \
  --output /SERVER/STAGE7P/PRIVATE/selection_roster.json
```

运行服务器 S1 full-roster driver，生成 `/SERVER/STAGE7P/PRIVATE/selection_traces.json`。`replay` 可做
额外本地审计，但 winner-lock 本身也会 exact replay，因此不要把 replay 输出当作新的选择数据：

```bash
switchdoor-stage7p replay \
  --phase selection \
  --traces /SERVER/STAGE7P/PRIVATE/selection_traces.json \
  --roster /SERVER/STAGE7P/PRIVATE/selection_roster.json \
  --root-manifest /SERVER/STAGE7P/PRIVATE/selection_root_manifest.json \
  --exclusion-union /SERVER/STAGE7P/STATE/selection_exclusion_union.json \
  --model-manifest /SERVER/STAGE7P/STATE/model_manifest.json \
  --shortlist-lock /SERVER/STAGE7P/STATE/shortlist_lock.json \
  --screen-rows /SERVER/STAGE7P/PRIVATE/screen_rows.json \
  --screen-receipts /SERVER/STAGE7P/PRIVATE/screen_receipts.json \
  --snapshot-manifest /SERVER/STAGE7P/PRIVATE/snapshot_manifest.json \
  --output /SERVER/STAGE7P/PRIVATE/selection_outcomes.json

switchdoor-stage7p lock-selected-challenger \
  --selection-traces /SERVER/STAGE7P/PRIVATE/selection_traces.json \
  --selection-roster /SERVER/STAGE7P/PRIVATE/selection_roster.json \
  --selection-root-manifest /SERVER/STAGE7P/PRIVATE/selection_root_manifest.json \
  --selection-exclusion-union /SERVER/STAGE7P/STATE/selection_exclusion_union.json \
  --model-manifest /SERVER/STAGE7P/STATE/model_manifest.json \
  --shortlist-lock /SERVER/STAGE7P/STATE/shortlist_lock.json \
  --screen-rows /SERVER/STAGE7P/PRIVATE/screen_rows.json \
  --screen-receipts /SERVER/STAGE7P/PRIVATE/screen_receipts.json \
  --snapshot-manifest /SERVER/STAGE7P/PRIVATE/snapshot_manifest.json \
  --output /SERVER/STAGE7P/STATE/selection_lock.json
```

### 4.2 Lock 后的 S2 fresh confirmation

下面三步只能在 selection lock 完成后执行：

```bash
switchdoor-stage7p build-confirmation-exclusion \
  --selection-exclusion-union /SERVER/STAGE7P/STATE/selection_exclusion_union.json \
  --selection-root-manifest /SERVER/STAGE7P/PRIVATE/selection_root_manifest.json \
  --shortlist-lock /SERVER/STAGE7P/STATE/shortlist_lock.json \
  --selection-lock /SERVER/STAGE7P/STATE/selection_lock.json \
  --output /SERVER/STAGE7P/STATE/confirmation_exclusion_union.json

switchdoor-stage7p build-roots \
  --phase confirmation \
  --exclusion-union /SERVER/STAGE7P/STATE/confirmation_exclusion_union.json \
  --selection-lock /SERVER/STAGE7P/STATE/selection_lock.json \
  --selection-exclusion-union /SERVER/STAGE7P/STATE/selection_exclusion_union.json \
  --selection-root-manifest /SERVER/STAGE7P/PRIVATE/selection_root_manifest.json \
  --shortlist-lock /SERVER/STAGE7P/STATE/shortlist_lock.json \
  --output /SERVER/STAGE7P/PRIVATE/confirmation_root_manifest.json

switchdoor-stage7p build-roster \
  --phase confirmation \
  --root-manifest /SERVER/STAGE7P/PRIVATE/confirmation_root_manifest.json \
  --exclusion-union /SERVER/STAGE7P/STATE/confirmation_exclusion_union.json \
  --model-manifest /SERVER/STAGE7P/STATE/model_manifest.json \
  --shortlist-lock /SERVER/STAGE7P/STATE/shortlist_lock.json \
  --selection-lock /SERVER/STAGE7P/STATE/selection_lock.json \
  --selection-exclusion-union /SERVER/STAGE7P/STATE/selection_exclusion_union.json \
  --selection-root-manifest /SERVER/STAGE7P/PRIVATE/selection_root_manifest.json \
  --screen-rows /SERVER/STAGE7P/PRIVATE/screen_rows.json \
  --screen-receipts /SERVER/STAGE7P/PRIVATE/screen_receipts.json \
  --snapshot-manifest /SERVER/STAGE7P/PRIVATE/snapshot_manifest.json \
  --output /SERVER/STAGE7P/PRIVATE/confirmation_roster.json
```

运行服务器 S2 full-roster driver，生成 `/SERVER/STAGE7P/PRIVATE/confirmation_traces.json`。可选 exact
replay 与正式 score 为：

```bash
switchdoor-stage7p replay \
  --phase confirmation \
  --traces /SERVER/STAGE7P/PRIVATE/confirmation_traces.json \
  --roster /SERVER/STAGE7P/PRIVATE/confirmation_roster.json \
  --root-manifest /SERVER/STAGE7P/PRIVATE/confirmation_root_manifest.json \
  --exclusion-union /SERVER/STAGE7P/STATE/confirmation_exclusion_union.json \
  --model-manifest /SERVER/STAGE7P/STATE/model_manifest.json \
  --shortlist-lock /SERVER/STAGE7P/STATE/shortlist_lock.json \
  --selection-lock /SERVER/STAGE7P/STATE/selection_lock.json \
  --selection-exclusion-union /SERVER/STAGE7P/STATE/selection_exclusion_union.json \
  --selection-root-manifest /SERVER/STAGE7P/PRIVATE/selection_root_manifest.json \
  --selection-traces /SERVER/STAGE7P/PRIVATE/selection_traces.json \
  --selection-roster /SERVER/STAGE7P/PRIVATE/selection_roster.json \
  --screen-rows /SERVER/STAGE7P/PRIVATE/screen_rows.json \
  --screen-receipts /SERVER/STAGE7P/PRIVATE/screen_receipts.json \
  --snapshot-manifest /SERVER/STAGE7P/PRIVATE/snapshot_manifest.json \
  --output /SERVER/STAGE7P/PRIVATE/confirmation_outcomes.json

switchdoor-stage7p score-confirmation \
  --traces /SERVER/STAGE7P/PRIVATE/confirmation_traces.json \
  --confirmation-roster /SERVER/STAGE7P/PRIVATE/confirmation_roster.json \
  --confirmation-root-manifest /SERVER/STAGE7P/PRIVATE/confirmation_root_manifest.json \
  --confirmation-exclusion-union /SERVER/STAGE7P/STATE/confirmation_exclusion_union.json \
  --model-manifest /SERVER/STAGE7P/STATE/model_manifest.json \
  --shortlist-lock /SERVER/STAGE7P/STATE/shortlist_lock.json \
  --selection-lock /SERVER/STAGE7P/STATE/selection_lock.json \
  --selection-exclusion-union /SERVER/STAGE7P/STATE/selection_exclusion_union.json \
  --selection-root-manifest /SERVER/STAGE7P/PRIVATE/selection_root_manifest.json \
  --selection-traces /SERVER/STAGE7P/PRIVATE/selection_traces.json \
  --selection-roster /SERVER/STAGE7P/PRIVATE/selection_roster.json \
  --screen-rows /SERVER/STAGE7P/PRIVATE/screen_rows.json \
  --screen-receipts /SERVER/STAGE7P/PRIVATE/screen_receipts.json \
  --snapshot-manifest /SERVER/STAGE7P/PRIVATE/snapshot_manifest.json \
  --stage7b-exclusion-union /SERVER/STAGE7B/historical_exclusion_union.json \
  --stage7b-root-manifest /SERVER/STAGE7B/confirmation_root_manifest.json \
  --stage7b-model-roster-lock /SERVER/STAGE7B/model_roster_lock.json \
  --incident-counts /SERVER/STAGE7P/STATE/incident_counts.json \
  --output /SERVER/STAGE7P/PRIVATE/score.json
```

最小 `incident_counts.json` 含三个非负整数：

```json
{
  "scientific_deviation_count": 0,
  "unresolved_infrastructure_interruption_count": 0,
  "unresolved_validity_threat_count": 0
}
```

最后在服务器生成 aggregate-only `compute_ledger.json`。字段必须与 `RESULT_CAPSULE.zh.md` 完全一致：
两个有界环境摘要、S0/S1/S2 三段 wall time、总 GPU-hours、基础设施 retry 总数和有界 runtime
adaptations；不能增加逐 root/row、cache identity 或路径。然后仅发布 capsule：

```bash
switchdoor-stage7p build-capsule \
  --score /SERVER/STAGE7P/PRIVATE/score.json \
  --compute-ledger /SERVER/STAGE7P/STATE/compute_ledger.json \
  --output /SERVER/STAGE7P/RETURN/result_capsule.json

switchdoor-stage7p validate \
  --kind capsule \
  --path /SERVER/STAGE7P/RETURN/result_capsule.json \
  --score /SERVER/STAGE7P/PRIVATE/score.json
```

## 5. 故障与数据边界

当前编码或规划的模型输出 malformed/non-finite 时由 core 使用 action 0 并保留在分母；在线 feedback
readout 无效时 core 不更新该方法状态。adapter 不自行 retry 或改 action。
身份、split、private-label firewall、budget、fixed denominator、guard/receipt replay 错误必须 fail closed。
纯环境差异可适配并记录；未解决的基础设施中断不能伪装成低分或 normal capsule。

完整 roots、snapshots、screen rows、S0 shared-node receipts、rosters、traces、outcomes、score、模型数据和
日志留在服务器。
只有 `/SERVER/STAGE7P/RETURN/result_capsule.json` 可以转达，具体禁止字段见
`RESULT_CAPSULE.zh.md`。
