# Stage 7F 服务器 RuntimeAdapter 与执行顺序

本包不猜服务器的 CUDA、checkpoint 路径或内部 tensor API。CLI 负责构造和验证 artifacts、锁定候选、
exact replay 与 aggregate scoring；真实模型加载和执行由一个很小的服务器 adapter/driver 完成。

## 1. 最小模型接口

实现 `switchdoor_stage7f.runner.FastRuntimeAdapter`：

```python
from switchdoor_stage7f.runner import FastLatent


class FastRuntimeAdapter:
    def load_frozen_mean4_stack(self, base_family_id: str): ...


class FastFrozenStack:
    @property
    def identity(self): ...

    def encode_rgb(self, rgb: bytes) -> FastLatent: ...

    def advance(self, parent_latent: FastLatent, action: int, typed_rule: int) -> FastLatent: ...

    def readout_members(
        self, latent: FastLatent, typed_rule: int
    ) -> tuple[float, float, float, float]: ...

    def normalized_rms_error(self, predicted: FastLatent, observed: FastLatent) -> float: ...
```

`FastLatent.handle` 可以是任意 accelerator object。`encode_rgb` 返回的真实 latent 还必须提供同一 latent
的 finite NumPy `real_audit_array`；`advance` 返回的 predicted latent 应只保留 device handle，通常令
`real_audit_array=None`，禁止为逐预测节点复制或 hash CPU tensor。

`advance` 必须恰好从 `parent_latent` 运行一个 action-conditioned P0 edge。不要每次从当前真实 latent
重新执行整个 prefix；core 的 prefix trie 会让每条物理 edge 在一个 decision 中最多计算一次。
整数条件编码也属于冻结科学接口：`action=0..4` 依次对应
`(UP, DOWN, LEFT, RIGHT, INTERACT)`，`typed_rule=0` 是 `same_color`、`typed_rule=1` 是
`cross_color`。adapter 必须复用上游 checkpoint 训练时的这套编码，不能自行换枚举顺序。

`readout_members` 固定按 `s0,s1,s2,s3` 返回四个 finite scalars。`normalized_rms_error` 必须在相同
latent 元素域上复现 Stage 7P 已登记公式，不能换成 cosine、L1 或其他归一化：

```text
numerator   = sqrt(mean((float64(z_pred) - float64(z_obs)) ** 2))
denominator = max(sqrt(mean(float64(z_obs) ** 2)), 1e-6)
value       = numerator / denominator
```

建议在 device 上完成并只返回 finite、非负 scalar，以免复制完整 predicted latent。接线测试必须用
`reference_normalized_rms_error` 对若干 toy tensors 核对 device 实现；误差不得跨越固定的 `0.20`
horizon gate，若不能证明等价则属于 scientific deviation。

`identity` 必须描述实际加载的 source revision、encoder checkpoint SHA、P0 model-state SHA、residual
scale、四个 V-cost state SHA，并声明 eval mode 与 gradients disabled。core 会与 Stage 7P model
manifest 的 `c0` 逐项比较。

adapter 不接收 planner method、root/world state、exact action cost 或 oracle plan，不搜索、不调用
environment step、不做 guard、不选动作、不更新 online state。OOM、I/O、device/process 故障抛出
`InfrastructureError`；finite/shape 等单次模型输出问题抛出 `ModelOutputError` 或返回能被 core 拒绝的值。

## 2. F0 / Episode driver

F0 driver 使用同一个 runner，流式写 JSONL：

```python
runner = FastScreenRunner(
    snapshot_manifest=snapshots,
    root_plan=root_plan,
    exclusion_union=exclusion,
    population_commitment=commitment,
    model_manifest=model_manifest,
    runtime=server_runtime,
)
for batch in runner.iter_registered_batches():
    for row in batch.rows:
        append_jsonl_once("f0_screen_rows.jsonl", row)
    append_jsonl_once("f0_compute.jsonl", batch.compute)
```

`f0_compute.jsonl` 用于服务器诊断缓存和吞吐，不进入最终报告的 F2 compute ledger；最终字段会明确标成
`scope=f2_only`，不得把它误称为三阶段总运行量。

F1/F2 driver 使用同一 core class；F1 的 `top2_lock=None`，F2 传入真实 lock：

```python
runner = EpisodeRunner(
    phase=phase,
    roster=roster,
    root_plan=root_plan,
    population_commitment=commitment,
    model_manifest=model_manifest,
    family_lock=family_lock,
    top2_lock=top2_lock_if_f2,
    runtime=server_runtime,
)
for trace in runner.iter_registered_traces():
    append_jsonl_once(f"{phase}_traces.jsonl", trace)
```

driver 的 create-once/append-once、断点索引和调度属于服务器工程实现。最终 JSONL 不能有空行，每个
`snapshot_id`/`row_id` 恰好出现一次。允许不同 root blocks 并行；同一 block 的登记顺序应保留。

## 3. 完整命令顺序

以下路径只是示例。服务器应使用新目录，artifact 输出不要覆盖已有文件。

```bash
uv sync
uv run switchdoor-stage7f audit-config

uv run switchdoor-stage7f build-exclusion \
  --stage7p-selection-exclusion /SERVER/STAGE7P/selection_exclusion_union.json \
  --stage7p-root-manifest /SERVER/STAGE7P/selection_root_manifest.json \
  --stage7p-root-manifest /SERVER/STAGE7P/confirmation_root_manifest.json \
  --model-manifest /SERVER/STAGE7P/model_manifest.json \
  --out /SERVER/STAGE7F/STATE/exclusion_union.json

uv run switchdoor-stage7f build-root-plan \
  --exclusion /SERVER/STAGE7F/STATE/exclusion_union.json \
  --model-manifest /SERVER/STAGE7P/model_manifest.json \
  --out /SERVER/STAGE7F/PRIVATE/root_plan.json

uv run switchdoor-stage7f build-snapshots \
  --root-plan /SERVER/STAGE7F/PRIVATE/root_plan.json \
  --exclusion /SERVER/STAGE7F/STATE/exclusion_union.json \
  --out /SERVER/STAGE7F/PRIVATE/snapshot_manifest.json

uv run switchdoor-stage7f build-population-commitment \
  --root-plan /SERVER/STAGE7F/PRIVATE/root_plan.json \
  --snapshots /SERVER/STAGE7F/PRIVATE/snapshot_manifest.json \
  --exclusion /SERVER/STAGE7F/STATE/exclusion_union.json \
  --model-manifest /SERVER/STAGE7P/model_manifest.json \
  --out /SERVER/STAGE7F/STATE/population_commitment.json
```

上面四步全部完成后，才允许调用 Stage 7F 模型。若 Stage 7P confirmation manifest 不存在，从
`build-exclusion` 命令中删掉对应参数；selection manifest 始终必需。

运行 F0 driver 得到 `f0_screen_rows.jsonl` 后：

```bash
uv run switchdoor-stage7f lock-f0 \
  --screen-rows /SERVER/STAGE7F/PRIVATE/f0_screen_rows.jsonl \
  --snapshots /SERVER/STAGE7F/PRIVATE/snapshot_manifest.json \
  --population-commitment /SERVER/STAGE7F/STATE/population_commitment.json \
  --model-manifest /SERVER/STAGE7P/model_manifest.json \
  --out /SERVER/STAGE7F/STATE/family_lock.json

uv run switchdoor-stage7f build-f1-roster \
  --root-plan /SERVER/STAGE7F/PRIVATE/root_plan.json \
  --population-commitment /SERVER/STAGE7F/STATE/population_commitment.json \
  --model-manifest /SERVER/STAGE7P/model_manifest.json \
  --family-lock /SERVER/STAGE7F/STATE/family_lock.json \
  --out /SERVER/STAGE7F/PRIVATE/f1_roster.json
```

运行 F1 driver 得到完整 `f1_traces.jsonl`，再锁 top 2：

```bash
uv run switchdoor-stage7f lock-f1 \
  --traces /SERVER/STAGE7F/PRIVATE/f1_traces.jsonl \
  --roster /SERVER/STAGE7F/PRIVATE/f1_roster.json \
  --root-plan /SERVER/STAGE7F/PRIVATE/root_plan.json \
  --model-manifest /SERVER/STAGE7P/model_manifest.json \
  --population-commitment /SERVER/STAGE7F/STATE/population_commitment.json \
  --family-lock /SERVER/STAGE7F/STATE/family_lock.json \
  --out /SERVER/STAGE7F/STATE/top2_lock.json

uv run switchdoor-stage7f build-f2-roster \
  --root-plan /SERVER/STAGE7F/PRIVATE/root_plan.json \
  --population-commitment /SERVER/STAGE7F/STATE/population_commitment.json \
  --model-manifest /SERVER/STAGE7P/model_manifest.json \
  --family-lock /SERVER/STAGE7F/STATE/family_lock.json \
  --top2-lock /SERVER/STAGE7F/STATE/top2_lock.json \
  --out /SERVER/STAGE7F/PRIVATE/f2_roster.json
```

运行 F2 driver 得到完整 `f2_traces.jsonl`，最后 exact replay 并生成唯一可转达报告：

```bash
uv run switchdoor-stage7f score-f2 \
  --traces /SERVER/STAGE7F/PRIVATE/f2_traces.jsonl \
  --roster /SERVER/STAGE7F/PRIVATE/f2_roster.json \
  --root-plan /SERVER/STAGE7F/PRIVATE/root_plan.json \
  --model-manifest /SERVER/STAGE7P/model_manifest.json \
  --population-commitment /SERVER/STAGE7F/STATE/population_commitment.json \
  --family-lock /SERVER/STAGE7F/STATE/family_lock.json \
  --top2-lock /SERVER/STAGE7F/STATE/top2_lock.json \
  --out /SERVER/STAGE7F/RETURN/development_report.json
```

`score-f2` 会拒绝缺失、重复、替换、超预算、错绑或 exact environment replay 不一致的 traces。低性能
本身不会被拒绝。
