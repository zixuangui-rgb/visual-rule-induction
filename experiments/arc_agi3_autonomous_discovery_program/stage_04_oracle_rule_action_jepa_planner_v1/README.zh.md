# Stage 4：Oracle Rule-Conditioned Action-JEPA Functional Bridge

状态：**科学设计已冻结；尚无正式训练或 confirmation 结果。**

本包只回答一个问题：在 fresh SwitchDoor topology orbits 上，正确的 oracle typed rule 能否条件化一个
单步 action-conditioned V-JEPA latent predictor，使规则变化产生正确的 future latent，并经同一个冻结的
latent-only StateValue 变成正确的第一步真实动作。

```text
当前真实 RGB --冻结 V-JEPA--> 当前 latent
当前 latent + 候选动作 + oracle typed rule --learned predictor--> 单步 successor latent
单步 successor latent --冻结 StateValue--> 分数 --五动作 argmax--> 选出将执行的第一动作
```

这里的诚实名称是“冻结 V-JEPA encoder + learned rule/action-conditioned latent predictor”。本实验不训练
V-JEPA encoder，也不包含 LLM/Reader、规则发现、历史建模、递归 latent rollout、在线更新或完整
ARC-AGI-3 agent。

## 实验最小结构

| 组件 | 本阶段状态 | 信息边界 |
|---|---|---|
| V-JEPA encoder 与 target branch | 冻结 | checkpoint/source/preprocess/pooling 全登记；只把真实 RGB 编成登记形状的 latent；target stop-gradient |
| `oracle_rule_jepa` predictor | 训练 | 只见当前 latent、候选动作、正确 typed rule id；action/rule 联合 condition 广播到 spatial tokens |
| `rule_blind_jepa` predictor | 训练 | 与主臂同容量、同初始化和顺序；规则 id 恒为 `blind_constant` |
| StateValue | 每个 seed 训练一个，评估时冻结并由两臂共享 | 只用去重后的真实 successor latent 和 rule-independent robust potential 训练；不见规则、动作或 private state |
| planner | 冻结代码 | 每个候选动作都必须取得 predictor receipt，再以同一 StateValue 评分 |
| exact engine | 非模型参考 | 只用于 root 资格化、数据生成、gold successor 与评分 |

数据的独立单位是 canonical single-level topology orbit。Mapping twins、两个 D4 visual twins、五个动作、
模型 seed 和两个 arms 都是 root 内重复测量。每个 root 的固定 causal cube 同时覆盖规则敏感交互、规则
无关交互、移动通过/阻挡与开门/关门状态；所有精确规模、seed、模型身份、训练超参数、分母和判据只以
`config/experiment.json` 为准。

除了第一动作主差，正式 scorer 还同时报告绝对 successor nRMSE（full 对 blind/copy-current 的 root-first
配对 CI）、rule/state donor assignment、五动作 successor-class assignment、strict 8-cell joint 与
real-next Value ceiling。Mandatory support 必须完整报告，但只有配置中明确带阈值的项目参与 promotion。

## 文件

- `config/experiment.json`：唯一机器科学事实源；
- `config/runtime.example.json`：服务器路径与设备示例，不是科学配置；
- `EXPERIMENT_PROTOCOL.zh.md`：研究问题、变量、分析与结论边界；
- `CLAUDE.md`：服务器 Agent 的执行合同；
- `RESULT_CAPSULE.zh.md`：严格有限回传合同；
- `src/switchdoor_stage4/`：root/cube、latent、模型、训练、冻结、规划、评分与 capsule 参考实现；
- `tests/`：配置、隔离、防泄漏、配对、冻结、planner firewall、固定分母和评分测试。

## 安装与本地检查

服务器可按实际 CUDA、依赖、缓存和调度器适配。参考安装方式：

```bash
cd /path/to/stage_04_oracle_rule_action_jepa_planner_v1
python3 -m pip install -e ../single_task_closed_loop_v1/environment/three_level_switchdoor_generator_v1
python3 -m pip install -e '.[test]'
cp config/runtime.example.json config/runtime.json
python3 -m pytest
switchdoor-stage4 audit-design --full-cubes
```

测试、`audit-design`、小规模 smoke 或随机权重运行只证明代码与合同自洽，不是模型实验结果。

## 服务器正式运行顺序

以下命令中的路径可调整；科学配置、split、训练 job、固定末 epoch、checkpoint 配对与评分规则不可调整。

```bash
STAGE4_RUN="artifacts/stage4_run"
mkdir -p "$STAGE4_RUN"

switchdoor-stage4 audit-design --full-cubes

switchdoor-stage4 prepare --split train --artifact-root "$STAGE4_RUN"
switchdoor-stage4 prepare --split validation --artifact-root "$STAGE4_RUN"
switchdoor-stage4 prepare --split reserved_smoke --artifact-root "$STAGE4_RUN"

switchdoor-stage4 cache-latents --split train \
  --runtime config/runtime.json --artifact-root "$STAGE4_RUN"
switchdoor-stage4 cache-latents --split validation \
  --runtime config/runtime.json --artifact-root "$STAGE4_RUN"
switchdoor-stage4 cache-latents --split reserved_smoke \
  --runtime config/runtime.json --artifact-root "$STAGE4_RUN"

switchdoor-stage4 smoke --runtime config/runtime.json --artifact-root "$STAGE4_RUN"

switchdoor-stage4 train --runtime config/runtime.json --artifact-root "$STAGE4_RUN"
switchdoor-stage4 evaluate --split validation \
  --runtime config/runtime.json --artifact-root "$STAGE4_RUN"

switchdoor-stage4 freeze --runtime config/runtime.json \
  --artifact-root "$STAGE4_RUN" --output "$STAGE4_RUN/freeze_receipt.json"

switchdoor-stage4 prepare --split confirmation --artifact-root "$STAGE4_RUN" \
  --freeze-receipt "$STAGE4_RUN/freeze_receipt.json"
switchdoor-stage4 cache-latents --split confirmation \
  --runtime config/runtime.json --artifact-root "$STAGE4_RUN" \
  --freeze-receipt "$STAGE4_RUN/freeze_receipt.json"
switchdoor-stage4 evaluate --split confirmation \
  --runtime config/runtime.json --artifact-root "$STAGE4_RUN" \
  --freeze-receipt "$STAGE4_RUN/freeze_receipt.json"

switchdoor-stage4 score --input "$STAGE4_RUN/results/confirmation_raw.jsonl" \
  --freeze-receipt "$STAGE4_RUN/freeze_receipt.json" \
  --output "$STAGE4_RUN/stage4_result_capsule.json"
```

Validation 是固定 rehearsal，不选择 seed、epoch、阈值或 architecture。Confirmation 只能在 config、
实际科学代码与 encoder adapter、pre-confirmation receipts、predictor/Value checkpoints、planner、scorer 与
registry 全部绑定同一 artifact root 后才进入正式流程，并且只正式运行一次。Formal evaluation 会额外生成
绑定 confirmation dataset/latent receipts、raw SHA 与 freeze SHA 的 execution receipt。
四个 split 的 root-manifest SHA 与 transition-semantic SHA 已事前登记；后者覆盖 RGB、state、action、
gold、distance 与 pair 语义，并允许等价 PNG 压缩字节不同。每个实际 PNG 仍须解码匹配登记 RGB SHA，
因此不能通过同时修改 manifest 与 dataset receipt 来改写真值或换帧。Latent receipt 绑定 cache 当时的 adapter 源码 SHA；freeze
还会把 checkpoint 的实际 tensor-state SHA、metadata 和 residual scale 与 training summary 对齐。
这里是可复现但不保密的 procedural freeze，不是声称 confirmation roots 对执行者不可见。
低分、collapse、输出失败或主差为负都必须保留并完成评分，不能选择性重跑。

## 有限回传

RGB、latents、逐行预测、checkpoint、root IDs、训练日志和 bootstrap payload 全部留在服务器。唯一允许
转达的正式结果是 scorer 自动生成的完整 canonical `stage4_result_capsule.json` 及其 SHA-256。Capsule
必须说明服务器内部只完成了正式 evaluation、receipt/roster 绑定检查与登记聚合；接收端没有做独立 raw
replay。SHA 只用于防止传错工件。基础设施未完成时不生成 capsule，只转达明确标为非实验结果的执行状态。

正结果最多资格化登记 population 上的 oracle-rule-conditioned 单步 latent/action bridge。它不说明模型
自己读出或发现规则，不证明 frozen encoder 被本实验训练，也不支持递归想象、在线世界模型学习、一般
ARC-AGI-3 能力或相对 exact dynamics 的优越性。
