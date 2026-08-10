# SwitchDoor J6 projector-method suite

这是 J6.4–J6.8 的统一入口，不保存第二份实验数字。请按以下顺序读取：

1. [`EXPERIMENT_PROTOCOL.zh.md`](EXPERIMENT_PROTOCOL.zh.md)：共同问题、配对与结论边界；
2. [`../_shared/switchdoor_j6_method_core_v1/config/suite.json`](../_shared/switchdoor_j6_method_core_v1/config/suite.json)：唯一机器事实源；
3. 对应方法包的 `EXPERIMENT_PROTOCOL.zh.md` 与 plugin；
4. [`runtime.example.json`](runtime.example.json)：仅作服务器路径/API适配模板。

五个预注册主比较共享同一组 `common.global16_reference` checkpoint：J6.4 多目标
对齐、J6.5 连续语义对齐、J6.6 latent 重构、J6.7 16-token student 蒸馏、J6.8
local16。J6.7 direct49 teacher 是必要的高带宽训练/机制 arm，不构成第六个 suite
主比较。总 checkpoint 网格仍为 7 recipes × 3 seeds = 21。

最短流程：运行内置 reference backend → 派生/审计 alignment records → 逐 seed 生成配对
raw projector/LoRA 初始化 artifacts → 训练 21 格 → dev 完整评分 → 冻结 registry →
确认本 suite 的 confirmation 状态 → 一次性评分相同 panel → 报告五个配对 root 差值。
没有性能硬门；性能差仍继续完整预注册流程。只有泄漏、错数据/权重、非有限计算、
分母变化或运行失败需要修复后重跑。

## 正式服务器 DAG

下面命令不绑定 GPU、CUDA、缓存或目录布局；服务器只需替换尖括号路径。五个方法包
和 shared core 必须来自同一 checkout。`runtime.base.json` 从本目录的
`runtime.example.json` 复制后，只填写真实 model/tokenizer 位置、dtype/device map 和
attestation；初始化字段由命令生成。

```bash
CORE=experiments/_shared/switchdoor_j6_method_core_v1
CFG=$CORE/config/suite.json
DATA=<J6.2_DATA_DIR>
LATENT=<J6.2_LATENT_DIR>
OUT=<J6_METHOD_SUITE_OUTPUT_DIR>
BASE_RUNTIME=<FILLED_RUNTIME_BASE_JSON>
PANEL_STATUS=<EXPLICIT_PANEL_STATUS>

python -m pip install -e "$CORE[server]" \
  -e experiments/switchdoor_j6_4_multitask_qformer_alignment_v1 \
  -e experiments/switchdoor_j6_5_semantic_embedding_alignment_v1 \
  -e experiments/switchdoor_j6_6_latent_reconstruction_v1 \
  -e experiments/switchdoor_j6_7_teacher_student_distillation_v1 \
  -e experiments/switchdoor_j6_8_locality_projector_v1

python -m switchdoor_j6_method_core validate-config --config "$CFG"
python -m switchdoor_j6_method_core derive-alignment \
  --config "$CFG" --data-dir "$DATA" --latent-dir "$LATENT" \
  --splits train \
  --output "$OUT/alignment_sources.jsonl"
```

每个 seed 先生成可复验初始化，再按下列依赖顺序训练。common 只训练一次，并由所有
五个主比较共同引用；不要在方法包内重训 control。

```bash
SEED=2026081601  # 随后同样运行 2026081602、2026081603
INIT="$OUT/init/$SEED"
python -m switchdoor_j6_method_core materialize-reference-init \
  --config "$CFG" --runtime "$BASE_RUNTIME" --seed "$SEED" --output-dir "$INIT"

# global16 runtime：common、J6.4、J6.5、J6.6、J6.8
python -m switchdoor_j6_method_core train-plugin \
  --plugin switchdoor_j6_method_core.common_plugin:build_plugin \
  --config "$CFG" --runtime "$INIT/global16_runtime.json" \
  --data-dir "$DATA" --latent-dir "$LATENT" \
  --alignment-sources "$OUT/alignment_sources.jsonl" --seed "$SEED" \
  --output-dir "$OUT/train/$SEED/common"
python -m switchdoor_j6_method_core train-plugin \
  --plugin j64_multitask_alignment.plugin:build_plugin \
  --config "$CFG" --runtime "$INIT/global16_runtime.json" \
  --data-dir "$DATA" --latent-dir "$LATENT" \
  --alignment-sources "$OUT/alignment_sources.jsonl" --seed "$SEED" \
  --output-dir "$OUT/train/$SEED/j64"
python -m switchdoor_j6_method_core train-plugin \
  --plugin j65_semantic_alignment.plugin:build_plugin \
  --config "$CFG" --runtime "$INIT/global16_runtime.json" \
  --data-dir "$DATA" --latent-dir "$LATENT" \
  --alignment-sources "$OUT/alignment_sources.jsonl" --seed "$SEED" \
  --output-dir "$OUT/train/$SEED/j65"
python -m switchdoor_j6_method_core train-plugin \
  --plugin j66_latent_reconstruction.plugin:build_plugin \
  --config "$CFG" --runtime "$INIT/global16_runtime.json" \
  --data-dir "$DATA" --latent-dir "$LATENT" \
  --alignment-sources "$OUT/alignment_sources.jsonl" --seed "$SEED" \
  --output-dir "$OUT/train/$SEED/j66"
python -m switchdoor_j6_method_core train-plugin \
  --plugin j68_locality_projector.plugin:build_plugin \
  --config "$CFG" --runtime "$INIT/global16_runtime.json" \
  --data-dir "$DATA" --latent-dir "$LATENT" \
  --alignment-sources "$OUT/alignment_sources.jsonl" --seed "$SEED" \
  --output-dir "$OUT/train/$SEED/j68"

# J6.7 必须先训练同 seed direct49 teacher，再绑定其真实 receipt 训练 student。
python -m switchdoor_j6_method_core train-plugin \
  --plugin j67_teacher_student.plugin:build_teacher_plugin \
  --config "$CFG" --runtime "$INIT/direct49_runtime.json" \
  --data-dir "$DATA" --latent-dir "$LATENT" \
  --alignment-sources "$OUT/alignment_sources.jsonl" --seed "$SEED" \
  --output-dir "$OUT/train/$SEED/j67_teacher"
python -m switchdoor_j6_method_core bind-student-runtime \
  --runtime "$INIT/global16_runtime.json" \
  --teacher-receipt "$OUT/train/$SEED/j67_teacher/training_receipt.json" \
  --seed "$SEED" --output "$INIT/student_runtime.json"
python -m switchdoor_j6_method_core train-plugin \
  --plugin j67_teacher_student.plugin:build_student_plugin \
  --config "$CFG" --runtime "$INIT/student_runtime.json" \
  --data-dir "$DATA" --latent-dir "$LATENT" \
  --alignment-sources "$OUT/alignment_sources.jsonl" --seed "$SEED" \
  --output-dir "$OUT/train/$SEED/j67_student"
```

对 21 个 receipt 使用各自相同的 plugin/runtime 先运行 `evaluate-plugin --split dev`。
映射固定如下；其中 teacher 用 `direct49_runtime.json`，student 用
`student_runtime.json`，其余用 `global16_runtime.json`。

| TAG | PLUGIN |
|---|---|
| common | `switchdoor_j6_method_core.common_plugin:build_plugin` |
| j64 | `j64_multitask_alignment.plugin:build_plugin` |
| j65 | `j65_semantic_alignment.plugin:build_plugin` |
| j66 | `j66_latent_reconstruction.plugin:build_plugin` |
| j67_teacher | `j67_teacher_student.plugin:build_teacher_plugin` |
| j67_student | `j67_teacher_student.plugin:build_student_plugin` |
| j68 | `j68_locality_projector.plugin:build_plugin` |

单格命令如下，替换对应 `PLUGIN`、`RUNTIME` 和 `TAG` 后遍历三个 seed 与七个 tag：

```bash
python -m switchdoor_j6_method_core evaluate-plugin \
  --plugin "$PLUGIN" --config "$CFG" --runtime "$RUNTIME" \
  --data-dir "$DATA" --latent-dir "$LATENT" --split dev \
  --checkpoint-receipt "$OUT/train/$SEED/$TAG/training_receipt.json" \
  --output-dir "$OUT/dev/$SEED/$TAG"
```

dev 只作预注册诊断，不设性能门。三 seed 全部完成后再冻结；glob 只负责传路径，
`freeze-suite` 会逐个重哈希并要求恰好 7 recipes × 3 seeds：

```bash
python -m switchdoor_j6_method_core freeze-suite --config "$CFG" \
  --receipt-files "$OUT"/train/*/*/training_receipt.json \
  --output "$OUT/checkpoint_registry.json"
python -m switchdoor_j6_method_core make-confirmation-registry \
  --config "$CFG" --data-dir "$DATA" --latent-dir "$LATENT" \
  --panel-status "$PANEL_STATUS" \
  --output "$OUT/confirmation_registry.json"
python -m switchdoor_j6_method_core authorize-confirmation --config "$CFG" \
  --checkpoint-registry "$OUT/checkpoint_registry.json" \
  --confirmation-registry "$OUT/confirmation_registry.json" \
  --output "$OUT/confirmation_authorization.json"
```

`PANEL_STATUS` 必须根据服务器掌握的真实访问历史显式选择，命令没有默认值：新生成且在
协议冻结后从未查看标签/结果的 panel 用 `protocol_frozen_fresh`；只能够证明未参与本
suite 训练与选择、但不能证明全项目从未解盲的用 `suite_train_selection_isolated`；若
J6.2/J6.3 或人工分析已经看过该 panel 的标签/结果，用 `post_unblinding_holdout`。第三种
仍可完整运行，但 report 和汇总会固定标记为不能声称 fresh/independent confirmation。

随后仍用上述每格原来的 plugin/runtime 执行下面的 confirmation 命令。它同时绑定三个
冻结文件，且只在 21 checkpoint registry 完成后才会开放 private label join：

```bash
python -m switchdoor_j6_method_core evaluate-plugin \
  --plugin "$PLUGIN" --config "$CFG" --runtime "$RUNTIME" \
  --data-dir "$DATA" --latent-dir "$LATENT" --split confirmation \
  --checkpoint-receipt "$OUT/train/$SEED/$TAG/training_receipt.json" \
  --checkpoint-registry "$OUT/checkpoint_registry.json" \
  --confirmation-registry "$OUT/confirmation_registry.json" \
  --confirmation-authorization "$OUT/confirmation_authorization.json" \
  --output-dir "$OUT/confirmation/$SEED/$TAG"
```

21 个报告全部产生后统一聚合：

```bash
python -m switchdoor_j6_method_core aggregate-suite --config "$CFG" \
  --checkpoint-registry "$OUT/checkpoint_registry.json" \
  --confirmation-registry "$OUT/confirmation_registry.json" \
  --confirmation-authorization "$OUT/confirmation_authorization.json" \
  --report-files "$OUT"/confirmation/*/*/report.json \
  --output "$OUT/suite_report.json"
```

输出目录必须按 checkpoint 分开，避免混写证据。
