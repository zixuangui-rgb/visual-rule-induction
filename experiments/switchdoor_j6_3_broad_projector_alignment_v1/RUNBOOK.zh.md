# J6.3 服务器执行手册

这里给出参考命令，不规定 GPU、CUDA、并行框架或绝对路径。服务器 Agent 可以把单进程 reference loop 换成等价的分布式实现，但需保留配置中的 global effective batch、样本顺序身份和两臂配对。

## 1. 安装与准备

从仓库根安装环境规则包，再安装本实验：

```bash
python -m pip install -e '/repo/root'
python -m pip install -e '/repo/root/experiments/switchdoor_j6_3_broad_projector_alignment_v1[train,test]'
```

设置运行时路径（名称仅作示意）：

```text
CFG=/repo/.../config/experiment.json
RUNTIME=/server/runtime.json
UPSTREAM=/server/j62_data
DATA=/server/j63_data
LATENTS=/server/j62_latents
RUN=/server/j63_runs
```

派生与审计：

```bash
j63-align validate-config --config "$CFG"
j63-align prepare-data --config "$CFG" --upstream-data "$UPSTREAM" --output "$DATA"
j63-align audit-data --config "$CFG" --data "$DATA"
j63-align audit-latents --config "$CFG" --upstream-data "$UPSTREAM" --data "$DATA" --latents "$LATENTS"
```

如果只想先检查接口，可在全新输出目录用 `--smoke-roots-per-split 1`；smoke 产物不能进入正式训练。

## 2. 每个 seed 的配对 alignment

以下命令要对 config 注册的三个 seed 和两个 arm 各运行一次。`P0` 必须指向该 seed 对应的 16-token 三字段 Stage-A checkpoint；同 seed 两臂使用同一个 P0。

```bash
j63-align train-alignment \
  --config "$CFG" --runtime "$RUNTIME" \
  --upstream-data "$UPSTREAM" --data "$DATA" --latents "$LATENTS" \
  --arm broad_alignment --seed 2026081301 \
  --initial-projector /server/p0_seed_2026081301 \
  --micro-batch 4 --gradient-accumulation 16 --data-parallel-replicas 1 \
  --output "$RUN/alignment/broad_alignment/2026081301"
```

`narrow_continue` 只替换 `--arm` 和输出目录。示例 `4×16×1=64` 是 reference loop 的单进程用法。该 loop 本身不实现 DDP；若服务器 Agent 换成真实的数据并行实现，可以使用其他乘积，但必须同时正确分片数据、聚合梯度并保持相同 global effective batch 与 optimizer-update 语义，不能只改 `--data-parallel-replicas` 数字。

## 3. 相同的规则 SFT

每个 aligned projector 分别执行：

```bash
j63-align train-rule-sft \
  --config "$CFG" --runtime "$RUNTIME" \
  --upstream-data "$UPSTREAM" --data "$DATA" --latents "$LATENTS" \
  --arm broad_alignment --seed 2026081301 \
  --aligned-projector "$RUN/alignment/broad_alignment/2026081301/projector.pt" \
  --micro-batch 2 --gradient-accumulation 16 --data-parallel-replicas 1 \
  --output "$RUN/rule_sft/broad_alignment/2026081301"
```

示例 `2×16×1=32` 对应规则 SFT 的 global effective batch。不得让某一臂多训练 epoch、更多 root 或更多 optimizer step。

## 4. 评估

dev 可用于确认执行是否完整，但不得选择 arm、epoch 或超参数。六个下游 checkpoint 均冻结后，分别运行 confirmation：

```bash
j63-align evaluate-rules \
  --config "$CFG" --runtime "$RUNTIME" \
  --upstream-data "$UPSTREAM" --data "$DATA" --latents "$LATENTS" \
  --arm broad_alignment --seed 2026081301 --split confirmation \
  --aligned-projector "$RUN/alignment/broad_alignment/2026081301/projector.pt" \
  --rule-checkpoint "$RUN/rule_sft/broad_alignment/2026081301" \
  --output "$RUN/eval/broad_alignment/2026081301"
```

六份 `report.json` 全部完成后：

```bash
j63-align summarize --config "$CFG" \
  --reports <report1.json> <report2.json> <report3.json> \
            <report4.json> <report5.json> <report6.json> \
  --output "$RUN/final_summary.json"
```

`--reports` 接受六个实际路径；不能漏掉低分 seed 或 arm。

## 5. 信息可恢复性诊断

raw JEPA latent 运行一次；六个 aligned projector 各运行一次 projected probe：

```bash
j63-align probe-recoverability \
  --config "$CFG" --upstream-data "$UPSTREAM" --data "$DATA" --latents "$LATENTS" \
  --representation raw_jepa_latent --device cuda \
  --output "$RUN/probes/raw"

j63-align probe-recoverability \
  --config "$CFG" --upstream-data "$UPSTREAM" --data "$DATA" --latents "$LATENTS" \
  --representation projected_soft_tokens \
  --projector "$RUN/alignment/broad_alignment/2026081301/projector.pt" \
  --device cuda --output "$RUN/probes/broad_alignment/2026081301"
```

probe 使用 gold state 作为离线监督 decoder；其结果不进入 projector、LLM 或主评估输入。

## 6. 需要回传

- `final_summary.json`。
- 六份 rule `report.json + records.jsonl`。
- alignment 和 probe 的 report。
- 六份 `training_meta.json`、实际 runtime 元数据和任何兼容性适配说明。

如果上游 confirmation 已被此前项目实验查看，应在报告中称其为“J6.3 训练/选择未使用的 held-out follow-up”，而不是全项目意义上的 fresh confirmation。若服务器能在协议冻结后生成同格式、root/orbit/PNG 全新面板，则优先使用该面板并记录来源。
