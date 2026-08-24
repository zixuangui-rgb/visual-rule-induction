# Stage 2：Oracle typed rule 条件下的视觉动作

状态：**参考实现；尚未产生服务器训练或正式 confirmation 结果。**

本包检验一个窄而关键的问题：在公开目标指定的任务中，模型已得到正确的类型化规则时，
能否联合当前 RGB 与完整真实因果历史选择下一真实动作；当输入中的规则字段单独改变时，动作
是否按正确方向改变。

```text
当前与历史真实 RGB + 已执行动作/事实状态 + oracle TransitionRule + GoalSpec
  -> 冻结 V-JEPA + learned projector/Qwen LoRA action policy
  -> 注册候选集中的一个下一动作
```

这里不训练规则 reader，不接 Stage 1B checkpoint，不预测候选未来，也不加入 Predictor、
Value、RL 或 test-time update。完整科学合同见 `EXPERIMENT_PROTOCOL.zh.md`；唯一机器科学
事实源是 `config/experiment.json`；服务器执行边界见 `CLAUDE.md`。

## 包结构

```text
config/experiment.json       唯一机器科学配置
config/runtime.example.json  服务器环境适配示例，不是科学合同
config/checkpoint_registry.example.json  21-cell registry 形状示例
config/checkpoint_map.example.json       服务器 checkpoint 目录映射示例
prompts/action_policy.txt    冻结前登记的动作任务文本
src/switchdoor_stage2_action 数据、模型接口、训练、评估、评分与报告
tests/                       核心合同测试
examples/                    仅用于理解字段的非正式示例
SERVER_RETURN_TEMPLATE.zh.md 唯一服务器回传文档合同
```

运行产生的 data、latents、checkpoints、逐行预测和评分工件不进入 Git。服务器保留这些
原始工件，最终只传回 `STAGE2_SERVER_REPORT.md`，并在其中登记可解析路径和 SHA-256。

## 本地最短检查

从本目录运行：

```bash
python3 -m pip install -e ../../../ -e '.[runtime,test]'
python3 -m pytest
python3 -m switchdoor_stage2_action validate-config
python3 -m switchdoor_stage2_action --help
```

测试、数据 smoke 或随机小模型只能证明参考实现和合同自洽，不能写成 Stage 2 模型结果。

## 服务器执行顺序

先复制并按真实环境填写 runtime 配置；路径、loader、device 和 launcher 可调整：

```bash
mkdir -p artifacts
cp config/runtime.example.json artifacts/runtime.json
STAGE2_DATA="${STAGE2_DATA:-$PWD/artifacts/data}"
STAGE2_LATENTS="${STAGE2_LATENTS:-$PWD/artifacts/latents}"
mkdir -p "$STAGE2_DATA" "$STAGE2_LATENTS"
python3 -m switchdoor_stage2_action validate-config
python3 -m switchdoor_stage2_action run-order > artifacts/registered_run_order.json
```

如果实际 loader/runner 使用本包 `src/` 之外的适配代码，先冻结一份文件列表，并从第一次正式
`train` 开始，对每个 `train`、`evaluate-decisions`、`evaluate-episodes` 和最终
`freeze-registry` 都传入完全相同的
`--implementation-files FILE [FILE ...]`。若只用本包参考实现则省略该参数；不要等训练完成后
才在 freeze 时新增适配文件，否则 checkpoint 中登记的 implementation identity 不再匹配。

在 confirmation 之前完成数据合同检查、latent 缓存、preflight、全部注册训练与 dev 演练：

```bash
python3 -m switchdoor_stage2_action materialize \
  --splits preflight train dev --output-dir "$STAGE2_DATA"
python3 -m switchdoor_stage2_action audit-data --data-dir "$STAGE2_DATA" \
  > artifacts/data_audit_pre_confirmation.json
python3 -m switchdoor_stage2_action cache-latents \
  --data-dir "$STAGE2_DATA" --output-dir "$STAGE2_LATENTS" \
  --runtime artifacts/runtime.json
python3 -m switchdoor_stage2_action preflight --help
```

随后对 `config/experiment.json` 注册的每个 `recipe × seed` 各运行一次 `train` 和
`evaluate-decisions`；自然 `evaluate-episodes` 只运行配置登记的三个 `qwen_full` seed，并在
同一 checkpoint 上配对正确/response-flipped supplied rule。具体服务器路径、分片和批处理
参数以各命令 `--help` 为准；不得漏掉失败或低分组合，也不得用 dev 选择 seed、epoch、
prompt 或 recipe。

```bash
python3 -m switchdoor_stage2_action train --help
python3 -m switchdoor_stage2_action evaluate-decisions --help
python3 -m switchdoor_stage2_action evaluate-episodes --help
```

全部 21 个 checkpoint、prompt、inference/scoring code 与 checkpoint registry 冻结后，才可
生成和查看 confirmation。之后缓存 confirmation 的真实帧 latent，完整评估全部注册
checkpoint，再统一评分和渲染报告：

```bash
python3 -m switchdoor_stage2_action freeze-registry \
  --checkpoint-map artifacts/checkpoint_map.json \
  --source-commit "$(git rev-parse HEAD)" \
  --dev-decision-labels "$STAGE2_DATA/decisions/dev.jsonl" \
  --dev-episode-labels "$STAGE2_DATA/episodes/dev.jsonl" \
  --dev-decision-results artifacts/dev/decisions \
  --dev-episode-results artifacts/dev/episodes \
  --output artifacts/checkpoint_registry.json
python3 -m switchdoor_stage2_action materialize \
  --splits confirmation --output-dir "$STAGE2_DATA" \
  --checkpoint-registry artifacts/checkpoint_registry.json
python3 -m switchdoor_stage2_action audit-data --data-dir "$STAGE2_DATA" \
  > artifacts/data_audit_confirmation.json
python3 -m switchdoor_stage2_action cache-latents \
  --data-dir "$STAGE2_DATA" --output-dir "$STAGE2_LATENTS" \
  --runtime artifacts/runtime.json

python3 -m switchdoor_stage2_action evaluate-decisions --help
python3 -m switchdoor_stage2_action evaluate-episodes --help
python3 -m switchdoor_stage2_action score \
  --decision-labels "$STAGE2_DATA/decisions/confirmation.jsonl" \
  --decision-predictions artifacts/confirmation/decisions \
  --episode-labels "$STAGE2_DATA/episodes/confirmation.jsonl" \
  --episode-results artifacts/confirmation/episodes \
  --checkpoint-registry artifacts/checkpoint_registry.json \
  --confirmation-exposure-receipt \
    "$STAGE2_DATA/receipts/confirmation_exposure.json" \
  --output artifacts/canonical_score.json

python3 -m switchdoor_stage2_action report \
  --identity artifacts/report_identity.json \
  --runtime artifacts/runtime.json \
  --validity artifacts/report_validity.json \
  --checkpoint-completion artifacts/checkpoint_completion.json \
  --score artifacts/canonical_score.json \
  --artifacts artifacts/artifact_index.json \
  --conclusion "本句仅作 operator 解释，不参与自动判定。" \
  --next-step "依据自动结果状态执行下一实验或最小修复。" \
  --output STAGE2_SERVER_REPORT.md
```

`score --output artifacts/canonical_score.json` 生成一个同时包含 `decision_score` 与
`episode_score` 的唯一评分对象；`report --score artifacts/canonical_score.json ...` 直接消费
该对象，不拆分或手工重抄指标。Score 同时登记实际 labels/raw rows 的 path/SHA；report 会在
服务器上重新读取这些绑定文件，重放逐行 execution identity/grid 检查并运行一次确定性
scorer；换模型输出、手写 aggregate 或只改 CI 的 JSON 都不能通过。
`report_identity.json`、`report_validity.json`、
`checkpoint_completion.json` 与 `artifact_index.json` 必须从 registry、audit、score 和实际文件
receipts 组装；字段合同见 `SERVER_RETURN_TEMPLATE.zh.md`，输入路径索引见
`config/report_input.example.json`。

若注册停止条件在完整评分前触发，仍使用同一条 `report` 命令：score 文件的两个值均写成空
对象或 `NOT_AVAILABLE`，validity 增加 `early_stop`，identity 中尚未产生的 implementation、
model binding 或 freeze 对象以 `{status, reason}` 据实说明。Renderer 会自动输出
`EARLY_INVALID / CONTRACT_INVALID`，未运行工作不会被伪装成模型阴性结果。

服务器可以替换环境加载、启动、存储、并发和性能实现，但必须保持 root 配对、模型可见
输入、训练 recipe、固定分母、确认集时序和评分语义。正式报告结构只见
`SERVER_RETURN_TEMPLATE.zh.md`。

## 结论边界

最高结果只说明：在公开目标指定的注册合成 SwitchDoor 任务上，冻结 base 的 learned action
policy 能使用正确 typed rule 与真实视觉历史，并优于匹配的 rule-blind 控制。本设计不单独
识别 GoalSpec 使用；它也不说明
模型自己发现了规则，不说明 Predictor 已受规则控制，不证明 JEPA 必要，也不是
ARC-AGI-3 benchmark 结果。
