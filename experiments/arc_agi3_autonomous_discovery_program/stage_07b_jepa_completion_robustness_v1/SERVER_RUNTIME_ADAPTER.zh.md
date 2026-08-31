# Stage 7B 服务器适配器合同

本包有两个独立的 `module:factory` 接口：模型 runtime adapter 只在一次性子进程中把服务器模型
物化为数据；runner adapter 用于 ledger 已 acquisition 的单行真实闭环。
`config/runtime.example.json` 只是环境配置示例，CLI 不会把它当作科学 artifact registry。
其中顶层 `formal_core_device` 必须是 `cpu`、`mps`、`cuda` 或 `cuda:N`；它指定 core 重建 canonical
modules 的目标设备，不是科学变量，服务器可按实际环境调整并记录。

## 1. 模型 runtime adapter

命令参数示例：

```text
--runtime-adapter server_stage7b_runtime:make_model_runtime
--runtime-config /SERVER/STAGE7B/runtime.json
```

Factory 接收已解析的 JSON object，返回实现以下方法的对象：

```python
from switchdoor_stage7b.replay import LoadedEncoder, LoadedModelStack


class ModelRuntime:
    def load_model_stack(
        self,
        base_family_id: str,
        head_or_ensemble_id: str,
        readout_aggregation: str,
    ) -> LoadedModelStack: ...


def make_model_runtime(config: dict) -> ModelRuntime: ...
```

Factory 与 `load_model_stack` 都只在隔离子进程内执行。返回值在该子进程内必须含实际对象，而不是
自报 identity：

```python
LoadedModelStack(
    encoder=LoadedEncoder(
        module=actual_vjepa_nn_module,
        checkpoint_path=actual_checkpoint_path,
        source_root=actual_vjepa_git_checkout_root,
    ),
    predictor=actual_p0_nn_module,
    readouts=(actual_vcost_nn_module, ...),
)
```

Formal materializer 对三个 base 和 `s0/s1/s2/s3` 各请求一次 `single` stack；每次必须只返回指定 slot
的一个 readout。同一 base 的四次调用必须给出相同 predictor state，全部调用必须给出同一 V-JEPA
checkpoint/source/state；不得按请求顺序改变模型。Runner 若复用同一 factory 组装 `mean4`，必须严格按
`s0,s1,s2,s3` 等权组合。

子进程把 module state 转成 finite、contiguous CPU tensors，保存 create-once state files，并输出一个
自哈希 materialization manifest。只有以下数据跨进程边界：

- V-JEPA checkpoint/source 的绝对服务器路径；
- encoder、三个 P0 与十二个 V-cost 的 tensor state files 及 SHA-256；
- `formal_core_device` 和 materialization digest。

Adapter 的 Python module、对象、class、forward、hook、monkeypatch 与全局状态都不会传给 formal
core。该临时 bundle 留在正式临时目录，并在正常原子包发布前删除；adapter 不能自报 core source
revision、model hash 或正式结果。

Formal core 把上述 bundle 当作不可信数据，并自行完成以下验证；adapter 不得替代或绕过：

- 对 V-JEPA checkpoint 文件算 SHA-256，读取登记 checkpoint key，并将实际 encoder
  `state_dict` 的值与 schema 和 checkpoint state 比较；
- 检查 V-JEPA source root 的 Git HEAD、登记模型源码 subtree、实际 class source，以及 canonical factory
  导入的 checkout 内 Python 文件；拒绝来自另一个同名 checkout 的缓存模块；
- 对实际 P0 和 V-cost `state_dict` 重算 value hash 与 Stage 7 tensor schema；
- 用登记 `vit_base(**model_factory_kwargs)` 重建 V-JEPA 并 strict-load checkpoint；用
  `build_pcont(0)`/`build_vcost(0)` 重建 P0/V-cost 并 strict-load 已验 state；
- 不导入或执行 runtime module 的非参数配置、hook 与 instance forward，只执行 canonical modules；将其设为
  `eval()`、`requires_grad=False`，并在完整 replay/diagnostic 前后重算 state 与非参数架构 identity；
- 用登记预处理执行 V-JEPA，要求输出浮点 finite `[1,576,768]`，再由 core 池化为
  `[1,49,768]`；
- 调用 `P0.predict_next(latents, actions, rules, residual_scale)`，要求返回同 tail shape；
- 调用 `V-cost(latents, rules)`，要求每个 node 正好一个 finite scalar。

正式执行还会在 adapter 前后及原子发布前重放预先冻结的 `core_source_manifest`；revision 由受保护
源码/config 字节自动派生，adapter 无权提供或修改。Checkpoint、源码、state、schema、source
manifest 或接口身份不匹配是 ContractError。实际 V-JEPA/P0/V-cost 输出不是 Tensor/浮点、shape 错误
或含 NaN/Inf 才走登记的 action-0 model-output fallback；OOM 和运行时异常是 InfrastructureError。

## 2. Runner adapter

命令参数示例：

```text
--runner-adapter server_stage7b_runtime:make_runner
--runner-config /SERVER/STAGE7B/runtime.json
```

Factory 接收同类 JSON object，返回：

```python
from collections.abc import Mapping


def make_runner(config: dict):
    def run_one_claimed_row(row_id: str) -> Mapping: ...

    return run_one_claimed_row
```

`run_one_claimed_row` 只执行传入的一个 frozen roster row，并返回一个完整
`switchdoor-stage7b-raw-episode-trace-v1` object。它必须：

1. 从冻结 roster/root manifest/model lock 解析该 row，禁止自行选择 arm/head/root；
2. 为该 row 创建独立 exact engine clone，依次执行 L2、reset、L3；
3. 每个 nonterminal state 从真实 RGB 重新编码，调用
   `switchdoor_stage7b.planner.plan_action` 或语义完全相同的实现；
4. 只执行选中的第一个真实动作，并保存 raw decision、完整 planner receipt、RGB digest、terminal 与
   wall time；
5. 遵守 cap；terminal 后不再执行动作；predicted latent 不写入真实 history；
6. 返回值的 `row_id` 必须等于输入，且不得包含第二次尝试或选优结果。

Runner 的第一次正式模型计算只能发生在 `run-claimed-trace` 已持久化 `ACQUIRED` 之后。不能先直接
调用 runner 再补 claim，不能让 runner 自己写 ledger，也不能在异常后重算同一 row。Core 后续会从
manifest boards 独立构造环境并逐动作重放，runner 自报结果不会直接进入 score。

## 3. 预检与正式故障

在正式 fresh roots/ledger 外，用合成 fixture 完成以下预检：全部三个 base 与 12 个 head 可加载并能被
子进程物化；`formal_core_device` 可用；canonical factory 能 strict-load bundle；single/mean4、
H1/depth<=2、true/wrong 都能生成 schema-valid trace；SQLite 所在文件系统支持事务和持久写；并行
worker 能遵守 block 内 acquisition 顺序。

正式 `ACQUIRED` 之后的进程或基础设施故障不可恢复。本版本没有 step-level durable journal，不能重发
lease 或创建第二份 formal ledger；应停止正常结果链并生成 invalid capsule。

全部 first-final rows 完成后，只能调用 `formal-evaluate`。不存在独立的正式
`execution-audit`/`score`/`diagnose`/normal-`capsule` 命令；它们的顺序由 core 在同一进程内固定，结果
只在完整成功后原子发布。
