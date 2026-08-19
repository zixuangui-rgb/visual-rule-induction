# SwitchDoor R1：Oracle Rule → Predictor Context Adapter

这是一个**实验包，不是实验结果**。它只资格化一条输出侧接口：在冻结 JEPA encoder
和三个 J2f Predictor lineage 的情况下，正确的四规则 DSL 能否经一个很小的
`RuleContextAdapter` 改变 Predictor 的原生 history context，使预测后继随规则正确变化。

正式枚举、数字、阈值、seed 和来源身份只以
[`config/experiment.json`](config/experiment.json) 为机器事实源；本文只说明运行顺序和
结论边界。

## 一句话结构

```text
oracle TransitionRule
  -> 固定的两字段 two-hot code
  -> 4→32→128 Adapter（4384 参数）
  -> frozen P0 native history_context + delta
  -> frozen Predictor predicted successor
```

唯一可训练模块类型是 Adapter。JEPA、Predictor、三个一一匹配的 decoder 和 Rule API
全部冻结。本轮不调用 LLM，不训练 Reader，也不做端到端联合训练；本 revision 也不接受
通用外部 planner 工厂参与资格判定。

## 关键设计

- `train/validation/confirmation = 4096/512/1280` 个独立 roots；
- 每个 root 固定 `8 contexts × 4 rules = 32 rows`；
- 每个 split 在 `topology × D4 × palette-slot` 的 32 个公开 strata 中等额；palette-slot
  只置换上游 salient renderer 已注册的 red/blue，不引入新颜色；
- 三个 Predictor lineages × 五个 Adapter seeds × 三个训练 arms，共 45 个注册训练结果；
- 正常实例训练 2048 updates，每次 32 个完整 roots，等于 16 次无放回完整遍历；若发生
  预注册的数值失败，则冻结最后有限状态、整项计 0 且禁止替换或重跑；
- `rule_blind_capacity` 使用固定非语义向量，`shuffled_rule_train` 使用唯一冻结 schedule；
- 正式统计是 10000 次分层、配对、root bootstrap。规则 twins、事件、lineage、seed 和
  decoder 都不增加独立样本量。

## 生命周期

数据不能一次全部生成：

1. 先运行 E0 Rule API、环境和小样本 smoke；
2. 显式生成 train，可同时生成 validation；生成过程不得读取模型分数；
3. 从 runtime 指定的 renderer factory 生成 `r896__salient__operational` RGB，绑定冻结
   V-JEPA，并按 J2f 来源语义保存可精确 round-trip 的 float16 latent cache；原生 history
   context cache、loss 与 scoring 使用 float32；
4. 绑定三组 Predictor→decoder 一一兼容 pair，收齐 45 个终态；正常实例到固定最后一步，
   注册数值失败实例保存 failure receipt；
5. 冻结 checkpoint registry 和 neutral tau，跑一次 validation 并保存完整 report；
6. 冻结与 validation 完全相同的分析代码，再生成 `confirmation_unlock_receipt`，单独解封
   confirmation；
7. 跑完整 rule-code intervention panel 和 root 级统计；不得根据 confirmation 换模型、
   阈值或 recipe。

`prepare_symbolic_data(splits=...)` 没有默认 split。confirmation 必须独立调用，并同时
绑定 checkpoint registry、validation report、analysis freeze 与 neutral tau receipt 的 SHA-256。
unlock 会重新验证这些实际工件，不接受只有若干伪造 hex 字符串的占位 receipt。该 unlock
身份同时写入 confirmation root manifest、symbolic split receipt 与 feature receipt；正式
评估必须与当前 unlock 完全一致。临时 smoke 只能取自机器配置事前冻结的 development
reserved bank；该 bank 使用独立 namespace/seed，每个 split 预留 32 个 roots。所有正式
train/validation/confirmation 生成入口都无条件排除完整 reserved orbit 集，因此即使服务器
前序 orbit 让正式采样序列后移，也不会撞到 smoke。smoke 不写入正式路径。

## 本地安装与入口

```bash
cd experiments/switchdoor_r1_oracle_rule_context_adapter_v1
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e '.[test]'
cp config/runtime.example.json config/runtime.json
switchdoor-r1 --help
```

服务器必须填写真实 checkpoint 与 renderer/encoder factory；工件位置可通过 `--base`、
`--checkpoint-dir`、`--output-dir` 或等价服务器包装器适配。路径、CUDA、GPU 拓扑、
micro-batch 和 worker 数可以适配；规则、split、完整 root 采样、模型输入、更新预算、
固定分母、指标和门不能改。

数据与接口的公开 Python API：

```python
from switchdoor_r1.data import (
    build_frozen_shuffled_schedule,
    frame_requests_from_bundles,
    generate_context_bundle,
    generate_root_manifest,
    load_context_rows,
    load_feature_records,
    load_frame_requests,
    load_root_manifest,
    prepare_symbolic_data,
    strict_pair_ids_by_factor,
    verify_context_bundle,
    verify_root_manifest,
)
```

frame manifest 只保存 renderer-neutral 的 `(world, state)` 请求。服务器的动态 factory
负责产生 canonical RGB；包不会猜测某个本机 renderer 路径。feature receipt 必须逐
`row_id × lineage` 记录缓存路径、shape、dtype 和内容 SHA-256。
45 个训练工件必须绑定同一个去路径 train feature receipt；validation/confirmation 会重载
当前 train、当前 split 及前序 split receipt，防止训练后覆盖 manifest 或偷偷更换
renderer/encoder factory。

## 服务器标准执行顺序

以下命令必须从本目录执行。`config/runtime.json` 中的模块名、checkpoint 路径、设备与
工程路径由服务器适配；示例中的 `replace_with...` 会被故意拒绝。

```bash
# 0. 合同与小样本符号 smoke
switchdoor-r1 smoke-symbolic --roots 2

# 1. 只生成 train/validation；confirmation 此时仍锁住
switchdoor-r1 prepare-data --runtime config/runtime.json --splits train validation
switchdoor-r1 verify-data --runtime config/runtime.json --splits train validation

# 2. 绑定真实 renderer、V-JEPA、3 个 Predictor 和 3 个 decoder，物化来源等价特征
switchdoor-r1 cache-features --runtime config/runtime.json --split train
switchdoor-r1 cache-features --runtime config/runtime.json --split validation

# 3. 只用 train target 冻结 neutral tau（同时保存 4096 个 root 值）
switchdoor-r1 freeze-neutral-tau

# 4. 完整收齐 45 个 job；成功项 fixed-final，注册数值失败项保留为零分终态
switchdoor-r1 train --runtime config/runtime.json
switchdoor-r1 freeze-checkpoints

# 5. validation 只演练一次，不得据此选择 checkpoint、seed、tau 或 recipe
switchdoor-r1 evaluate --runtime config/runtime.json --split validation

# 6. 确认实现不再修改后，冻结分析代码并解锁 confirmation
switchdoor-r1 freeze-analysis
switchdoor-r1 unlock-confirmation --validation-report results/validation_report.json
switchdoor-r1 prepare-data --runtime config/runtime.json --splits confirmation \
  --confirmation-unlock artifacts/confirmation_unlock.json
switchdoor-r1 cache-features --runtime config/runtime.json --split confirmation
switchdoor-r1 verify-data --runtime config/runtime.json \
  --splits train validation confirmation

# 7. 一次性正式确认
switchdoor-r1 evaluate --runtime config/runtime.json --split confirmation \
  --confirmation-unlock artifacts/confirmation_unlock.json \
  --analysis-freeze artifacts/analysis_freeze.json \
  --validation-report results/validation_report.json
```

本 revision 故意没有 `--planner-factory`：通用工厂能看到 target、gold action 或 scorer
metadata，无法支持可信的 planner 因果资格。functional projection 固定为
`indeterminate_no_registered_narrow_planner`。后续若要放行控制链，必须另注册一个不向
planner 暴露 gold/target/effect 的窄 request/output 协议。

## 结果如何解释

R1 的主问题是：同一个 checkpoint 收到 `r` 和单字段翻转后的 `r_flip` 时，是否在两个
方向都更接近各自的真实后继。blind/shuffled 必须完整落在注册的随机等价区间内；
mapping 与 response 必须分别通过，不能平均掩盖失败。

- 来源身份、数据配对、null bypass 或固定分母坏掉：`invalid`；
- 任一 job 出现预注册数值失败：`algorithmic_training_failure`；保留全部原始零分行，
  诊断数值稳定性，不能把失败 job 换 seed 或按原协议重跑；
- blind/shuffled 不等价于随机：`negative_control_non_equivalence`；先并列检查控制臂容量或
  优化、schedule 或配对、输入捷径和数据泄漏，不能预先认定是哪一种原因；
- 有 latent 信号但未过 neutral 或稳定性门：只记为 dynamics 未资格；
- decoder 的 real-next 正控失败：effect 结论 `indeterminate`，不是 Adapter 负结果；
- dynamics 与 effect/readout 都通过：冻结本轮 Adapter recipe，下一步另做窄接口 planner
  资格实验；
- functional projection 在本 revision 永远是 `indeterminate`，因此本包永远不会直接允许
  接入 Reader。独立 R2 Reader 实验仍可单独开展，但不能与控制链接通。

报告除 root-bootstrap 主结果外，还逐一给出三个 Predictor→decoder 配对、五个 Adapter
seed、LOLO 与 LOSO 的同口径点估计。它们只用于判断是否被某个技术重复驱动，绝不把
lineage 或 seed 当成额外样本量。

通过仍只表示固定四规则 SwitchDoor 中有一个可用的 oracle rule→Predictor 接口。它不
表示 LLM 已会读规则，不表示 JEPA 的必要性，也不表示历史推理或开放规则发现已经解决。

完整科学合同见
[`EXPERIMENT_PROTOCOL.zh.md`](EXPERIMENT_PROTOCOL.zh.md)，跨模块字段见
[`INTERFACE_CONTRACTS.zh.md`](INTERFACE_CONTRACTS.zh.md)，服务器协作边界见
[`CLAUDE.md`](CLAUDE.md)。
