# R1 跨模块接口合同

本文件只描述边界。固定数值与身份以 `config/experiment.json` 为准；任何服务器包装器
都必须产出这里的语义接口，而不要求复刻本机路径或内部 tensor 名称。

## 1. Rule API

合法对象只有：

```json
{
  "schema": "switchdoor.transition-rule.v1",
  "switch_to_door": "identity",
  "repeat_interaction": "toggle"
}
```

两个字段分别取二值，组成 `C0..C3`。编码不是四类 one-hot，而是：

```text
concat(one_hot(mapping, 2), one_hot(response, 2))
C0 [1,0,1,0]   C1 [1,0,0,1]
C2 [0,1,1,0]   C3 [0,1,0,1]
```

`parse_rule/serialize_rule` 拒绝额外字段、重复字段、非法类型和非法枚举。`None` 是接口
安全 sentinel：它绕过 Adapter 并走完全相同的 P0 路径，不是第五条规则。

公开 API：`TransitionRule`、`RULES`、`rule_from_id`、`encode_rule`、`flip_rule`、
`serialize_rule`、`parse_rule`。

## 2. Root manifest

每行至少保存：

```text
split, root_index, root_id, orbit_id, stratum_id,
stratum, world_id, world, grounding, generation_receipt
```

`root_id` 是统计单位；`orbit_id` 是忽略规则与 palette 标签的语义 D4 identity；
`stratum_id` 是公开的 `topology × D4 × palette-slot` 单元。palette 标签只能是来源
renderer 注册的 red/blue：identity=`[red,blue]`，swap=`[blue,red]`。同一 orbit 不能跨 split 或与
显式前序 commitment 重叠。`generation_receipt.selection_uses_model_score` 必须为 false。

公开 API：`generate_root_manifest`、`verify_root_manifest`、`load_root_manifest`、
`root_to_stratum_map`、`audit_split_isolation`。

前序 freshness 不绑定猜测路径。runtime 必须二选一：提供完整 orbit manifests，或记录
可审计的 fresh-generator namespace 承诺。

## 3. 32-row context bundle

每个 root 必须完整包含：

```text
mapping_slot0/1       两门 closed，在相应 switch 执行 INTERACT
response_slot0/1      两门 open，在相应 switch 再次 INTERACT
neutral_free_move     合法 MOVE
neutral_blocked_move  撞墙/边界 MOVE no-op
neutral_off_switch_interact0/1  两个非 switch 站位 INTERACT
```

每个 context 都有四条规则，不能抽样或拆 batch。每行至少保存 root/orbit/stratum、
`context_id`、`rule_id`、two-hot code、action、current/target symbolic state、真实 effect、
三个 flip rule ID、mapping/response pair ID、strict/neutral 标记与 history recipe。

`strict_pair_ids_by_factor(rows)` 返回 scorer 的唯一 pair registry；
`NEUTRAL_CONTEXT_IDS` 返回四个显式 neutral contexts。pair ID 是无向 pair，scorer 仍须保存
forward/reverse 两个方向。

## 4. history context

正式 R1 使用：

```text
h_null = frozen P0.encode_history(two placeholders, valid=[false,false])
h_rule = h_null + Adapter(rule_code)
```

Adapter 只产生 `[128]` 的 context delta，再由同一个冻结 Predictor `predict_next` 消费；
不是在输出 latent 上额外训练一个 query-only Predictor。MOVE 行必须精确绕过 Adapter。

`actual_history_context` 只作描述性参考：同 root、同 rule 的两个真实 INTERACT support
transitions 经冻结 `encode_history` 得到 context。它不训练 Adapter，不代替 null 主基线，
也不进入资格模型选择。

## 5. frame request 与 renderer

symbolic 数据层不输出 PNG。`frame_requests_from_bundles` 为 current、target 与 actual
history 中全部唯一状态生成：

```text
frame_key, root_id, orbit_id, stratum_id, world_id, state, roles
```

`resolve_frame_request(request, root)` 返回 renderer 的 canonical `(world, state)` 输入。
runtime renderer factory 可以适配服务器 API，但输出必须等价于冻结来源条件：
`r896__salient__operational`、salient profile、red/blue switch/door palette、896
resolution，并在 receipt 保存 factory source identity。amber/cyan 等新 palette 即使通过
real-next gate 也不等价，必须在渲染前拒绝。

## 6. feature receipt

每个 context row、每个 Predictor lineage 有一个 feature record：

```text
row/root/orbit/stratum/lineage identity
current_frame_key, target_frame_key
current_latent_path + SHA-256
target_latent_path + SHA-256
formal_history_context_path + SHA-256
actual_history_context_path + SHA-256
latent_shape=[49,768], history_context_shape=[128]
visual_condition_id=r896__salient__operational, render_resolution=896
latent_cache_dtype=float16, latent_cache_round_trip_exact=true
history_context_cache_dtype=float32, scoring_dtype=float32
```

latent 的 float16 cache 是复制 J1/J2f 来源分布，不是服务器自行选择的省显存优化；
保存后重载必须与注册的 float16 tensor 逐项相同。原生 `[128]` history context 缓存、
loss、距离和 scoring 均为 float32。目标 latent 和 scorer metadata 不得进入 Predictor
forward。每个 split 另有 `feature_cache_<split>.json`，必须绑定 scientific config、
root/context/frame/feature manifests、renderer/encoder factory identity、三组冻结来源身份和
内容摘要；训练与评估必须先验证该 receipt，不能只相信同名 `.npy`。
loader 还必须把每条 feature record 的 root/orbit/stratum/frame keys 与 canonical context row
逐项重绑，并要求同一 row 的三个 lineages 共享完全相同的 current/target latent 路径与内容
SHA；lineage 只能改变 Predictor/history context，不能改变视觉 gold。

45 个 checkpoint 与最终 registry 必须逐项保存同一个去路径 train FeatureStore receipt。
训练 receipt 还必须冻结 CLI batch-provider 路径及 config/data/environment/features/rule/loss/
schedule/training/source 语义源码；纯 validation/reporting 分析代码由后续 analysis freeze 管理，
不混入训练来源硬门。
正式 validation/confirmation 会重载当前 train receipt 并与 registry 完整比较；confirmation
还会把当前 renderer/encoder identity 与 validation report 比较。confirmation unlock 同时
绑定 validation report、registry、neutral tau 与 analysis freeze 的实际路径及内容身份；
只有若干 64 位字符串而没有可复核工件的伪 receipt 必须拒绝。

训练终态只能是 `complete` 或 `algorithmic_training_failure`。后者只覆盖机器配置列出的
五类数值失败，保存最后有限 Adapter 状态、失败 update 与原因；公开 checkpoint prediction
helper 必须拒绝该状态，正式 evaluator 则为该 run 的全部注册行直接生成
`model_failure`，不得调用部分训练 Adapter。provider、shape、pair、来源和环境错误不属于
该状态，必须 fail closed。

## 7. shuffled control artifact

唯一 builder 位于 `schedules.py`：

```python
build_shuffled_rule_schedule(root_ids, root_to_stratum=...)
save_shuffled_rule_schedule(schedule, path)
load_shuffled_rule_schedule(path, expected_file_sha256=...)
validate_shuffled_rule_schedule(schedule, ...)
```

artifact 保存 4096 个 `root→shift`、`root→stratum`、八个 context、global 与每个
`stratum\0context` 的 `4×4` contingency/MI、schedule SHA 和文件 SHA。data 阶段只构造并
保存一次；train 必须加载已有 artifact，禁止重建。某行的输入规则索引为：

```text
(gold_rule_index + frozen_root_shift) mod 4
```

因此每个 stratum×context 内 `I(input_rule; gold_rule)=0` 且 16 个格计数完全相同。

## 8. 训练 batch

`TrainingBatch` 代表一个或多个完整 roots。每个 root 必须恰有 32 rows，并提供：

```text
row_root_ids
current_latent [N,49,768]
target_latent  [N,49,768]
action [N]
gold_rule_index [N]
row_factor [N]                    mapping=0, response=1, neutral=2
counterfactual_pairs [P,2]
counterfactual_pair_factor [P]    mapping=0, response=1
neutral_pairs [Q,2]
neutral_mask [N]
```

所有 pair 都必须在同 root 内；strict pair 的 factor 必须与两端 `row_factor` 一致，
`neutral_mask` 必须逐项等于 `row_factor==2`。这样 absolute 项在三 factor 间等权，
counterfactual 项在 mapping/response 间等权。`training_structure_from_bundles` 是 symbolic
rows 到这些索引字段的唯一 data helper。每个 optimizer update 的有效 batch 是 32 个
不同完整 roots；micro-batch/gradient accumulation 可以改，但有效 root estimand 不能改。

## 9. 结果行与失败语义

正式 prediction row 必须始终产生 `ok` 或显式模型失败状态。NaN、timeout、非法 shape、
decoder 拒绝或动作缺失留在固定分母中计 0。只有注册请求丢失且无法补成失败行、来源
身份/配对被破坏、scorer 不可复现或 null bypass 失败，才使实验 `invalid`。

来源链有独立 `indeterminate` 边界：real-next decoder 正控失败不反写 latent。本 revision
不接受通用 planner row factory，也不注册 functional qualification；报告固定为
`indeterminate_no_registered_narrow_planner`。未来版本必须让包内保管 gold/scorer metadata，
只向冻结 planner 发送窄候选请求，才能建立可信功能门。
