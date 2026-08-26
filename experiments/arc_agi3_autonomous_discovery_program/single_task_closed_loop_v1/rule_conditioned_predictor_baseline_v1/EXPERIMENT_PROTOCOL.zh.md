# 机制盲动作条件 Predictor baseline v1

## 1. 唯一问题

> 在固定的 SwitchDoor `same_color / cross_color + open_only` 机制敏感配对上，只看当前
> public visual latent 和 action、看不到规则且在 pair 两端复用同一输出的 predictor，其下一 latent 的
> counterfactual endpoint assignment accuracy 是多少？

本实验只估计无显式规则信息时的结构 chance reference。单独这个数不能证明 predictor 质量、
matched-model 增益、规则被读取、规则改善预测、JEPA 优于其他表征、系统会规划或能完成
ARC-AGI-3。

## 2. 唯一结构 reference

`rule_blind_action_conditioned`：

- 输入仅为 frozen public visual latent、candidate action 和恒为零的 typed-rule channel；
- 输出下一 public visual latent；
- 不得输入规则、历史、private state、root/pair/seed/split 身份、目标 latent、未来帧或标签；
- 同一个 blind inference 的 prediction 与 status 必须复制到 pair 两个 endpoint；不允许分别
  调用后保留不同输出或非对称失败。

若服务器已有完全兼容且已冻结身份的 blind prediction tensor，直接复算，不重训。若没有，
本包不得临时选择一个 predictor 或 recipe。应先在独立的完整 predictor 协议中冻结实际模型；
copy、均值 latent、小模型或旧 parent 都不能冒充实测 blind output。

## 3. 数据与配对

正式 confirmation 固定为 128 个独立 canonical roots、每 root 6 个机制敏感 pairs、
3 个模型 seed。每个 pair 恰有两个 endpoint：`same_color` 和 `cross_color`。

pair 内必须满足：

1. 当前 public RGB 对应的 latent 相同；
2. candidate action 相同；
3. 两个真实下一 latent 不同；
4. 除隐藏 mapping 外，生成条件相同；
5. 该 current/action 确实是 rule-sensitive query。

root 是独立统计单位。两个 endpoint、pair 和 seed 都是 root 内的配对重复。train、development、
confirmation 的 root/orbit 不得交叉；confirmation 不得用于训练、checkpoint 选择、阈值选择或
adapter 调试。

三关环境 v1 的单一固定模板加 D4 变换不能冒充上述独立 root 集。服务器可复用已有的详细
原始数据、图像和 latent cache，但必须先证明其协议、split、encoder、preprocess、pair 与分母
一致。旧协议的汇总结果不能转换成这里的正式结果。

## 4. 原始数组合同

`canonicalize --input` 接收一个 NPZ，至少包含：

| 数组 | 形状 | 含义 |
|---|---:|---|
| `root_id` | `[N]` | canonical root |
| `pair_id` | `[N]` | root 内 pair |
| `model_seed` | `[N]` | `0/1/2` |
| `endpoint` | `[N]` | `same_color/cross_color` |
| `action` | `[N]` | 两 endpoint 相同的 action 标识 |
| `status` | `[N]` | `OK` 或 `MODEL_FAILURE` |
| `current` | `[N, ...]` | 当前 frozen public latent |
| `prediction` | `[N, ...]` | blind 预测；失败行允许非有限占位 |
| `own_target` | `[N, ...]` | 本 endpoint 的真实下一 latent |
| `counterfactual_target` | `[N, ...]` | 另一 endpoint 的真实下一 latent |

`current/prediction/own_target/counterfactual_target` 的单行形状必须完全相同。所有 target 和
current 必须有限。`MODEL_FAILURE` 行保留在固定分母，不能删除、补样或选择性重跑。

`source_receipt.json` 使用以下字段；SHA-256 均为 64 位小写十六进制：

```json
{
  "schema_version": 1,
  "adopted_protocol_id": "switchdoor-rule-blind-latent-predictor-baseline-v1",
  "source_protocol_id": "<actual-source-protocol>",
  "environment_protocol": "switchdoor-three-level-canonical-topology-v2",
  "split": "confirmation",
  "arm_id": "rule_blind_action_conditioned",
  "raw_npz_sha256": "<sha256>",
  "artifacts": {
    "data_manifest": {"path": "<path>", "sha256": "<sha256>"},
    "encoder_checkpoint": {"path": "<path>", "sha256": "<sha256>"},
    "preprocess_contract": {"path": "<path>", "sha256": "<sha256>"},
    "predictor_architecture_contract": {"path": "<path>", "sha256": "<sha256>"},
    "training_recipe": {"path": "<path>", "sha256": "<sha256>"}
  },
  "checkpoints_by_seed": {
    "0": {"path": "<path>", "sha256": "<sha256>"},
    "1": {"path": "<path>", "sha256": "<sha256>"},
    "2": {"path": "<path>", "sha256": "<sha256>"}
  },
  "model_visible_inputs": [
    "frozen_public_visual_latent",
    "candidate_action",
    "constant_zero_typed_rule_channel"
  ],
  "typed_rule_channel": "constant_zero",
  "pair_inference_policy": "one_blind_inference_copied_to_both_endpoints",
  "forbidden_inputs_absent": true,
  "confirmation_used_for_fit_or_selection": false
}
```

服务器的薄 adapter 只能完成字段映射、tensor 排序、格式转换和等价 dtype/device 迁移；
它必须把 source protocol、数据 manifest、encoder/checkpoint、预处理、arm 和原始 tensor
identity 写入 `source_receipt.json`。canonicalizer 会实际读取并核对 data manifest、frozen
encoder、preprocess、architecture、training recipe 和三个 blind checkpoint 的文件 SHA；
路径可迁移，device、batch、缓存和调度可适配。

## 5. 唯一指标

对每个 endpoint 计算 frozen latent 空间中的逐元素均方距离：

```text
d_own     = MSE(prediction, own_target)
d_counter = MSE(prediction, counterfactual_target)
correct   = 1[d_own < d_counter]
```

tie、`MODEL_FAILURE`、显式记录的缺失或非有限 prediction 一律记 0；若整行缺失则无法证明
固定分母完整，必须 fail closed。先对同一 root 内全部
`pair × endpoint × model_seed` 等权平均，再对 128 个 roots 等权平均：

```text
root_macro_rule_blind_counterfactual_endpoint_assignment_accuracy
```

这是唯一回传数，显示为百分比并保留四位小数。root-first bootstrap 区间和逐 root 值只写入
服务器内部 `canonical_score.json`，不进入回传 Markdown。

在完全相同 current/action 的确定性 blind pair 中，两个 endpoint 的 prediction 应相同；
无 tie 时该 endpoint 指标必为 50%，有 tie 或模型失败时可更低。因此该数主要审计 blind
pair 是否发生泄漏、tie 或失败，不衡量一般 next-latent 拟合质量。50% 是结构性参照，不得在未
核验实际 tensor、固定分母和失败行时冒充服务器实测结果。joint-pair accuracy 的结构性 0%
也不是本协议的 headline。

## 6. 有效性与结果边界

以下情况 fail closed，不生成正式 Markdown：

- row 网格不是 `128 roots × 6 pairs × 2 endpoints × 3 seeds`；
- pair 的 current/action 不同，target 没有互为 own/counterfactual，或 target 不可区分；
- OK 的 blind pair 预测不满足注册数值容差内的一致；
- rule、历史、private/identity/target 信息进入模型输入；
- raw tensor 无法绑定到实际数据、encoder、checkpoint、arm 和 source receipt；
- confirmation 参与训练/选择，或失败行被移出分母；
- scorer、metric、aggregation 或回传数被手工改写。

低分、0%、50%、大量模型失败或 blind 不具备有用预测能力都是合法结果。性能不是停止门。
