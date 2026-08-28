# Stage 3：主动规则消歧

本包运行一个最小的系统级主实验：在只有 `SAME_COLOR / CROSS_COLOR` 两个候选规则时，提前花一次
真实动作消歧，是否优于先硬提交一条规则、等任务反馈打脸后再纠正。

状态：**科学设计已冻结，尚无正式模型结果。** `audit`、单元测试和 exact-control smoke 只证明实验
可运行、处理变量可识别，不是 learned predictor 的实验结果。

## 为什么增加 diagnostic prelude

旧 L2/L3 拓扑中，均匀二规则下先试红或先试蓝的期望成本完全对称，直接比较 multi-belief 与
single-commit 会退化成任意颜色 tie-break。Stage 3 因此在两个执行关前增加一个公开的 7×7 诊断序幕：

- 不交互也能直接过关；
- 红开关恰好位于最短路径上；
- 主动臂只需多付一次 `INTERACT`；
- 真实开门效果能区分两个候选规则；
- 规则在后续 L2/L3 保持不变。

model-free frozen assay 验证：反应臂若 commit 错误，会在 L2 多付 5 个恢复动作；mapping twins 等权后，
主动 probe 的 1 动作成本对应 `reactive - active = 1.5` 个动作的结构 headroom。这个数不参与 learned
结果评分，也不用于换 root。

## 实验一览

```text
32 fresh Stage-3 composite roots
  × same/cross mapping twins
  × frozen conditioned-predictor seeds 0,1,2
  = 192 paired blocks
  × active_multi_belief / reactive_single_commit
  = 384 trajectories × 3 levels = 1152 level rows
```

Stage 3 不训练任何模块，不调用 Reader。唯一模型组件是实验 B 已冻结的三个 rule-conditioned tiny
predictor checkpoints。反应臂的初始 SAME/CROSS commit 在每个 seed 内对 32 roots 精确平衡，并由同一
root×seed 的两个 mapping twins 共享；因此每组恰好一真一错，不依赖颜色标签。

主指标是三个 level 的 penalized primitive actions 总和，主差为：

```text
reactive_single_commit - active_multi_belief
```

只在 root 内平均 mappings/seeds，再 bootstrap 32 个 canonical roots。零、负或不确定结果均为有效结果。

## 文件

- `config/experiment.json`：唯一机器科学事实源。
- `EXPERIMENT_PROTOCOL.zh.md`：科学合同和结论边界。
- `CLAUDE.md`：服务器 Agent 的不可改变项与适配权限。
- `CAPSULE_CONTRACT.zh.md`：严格有限回传合同。
- `config/runtime.example.json`：服务器路径示例，不是科学配置。
- `src/switchdoor_stage3/`：roster、belief、planner、runner、binding、scorer 与 capsule。
- `tests/`：结构、真实闭环、失败语义、评分和 capsule 测试。

## 安装与命令

服务器可按实际 CUDA、依赖和调度器适配。以下只是参考方式：

```bash
cd /path/to/stage_03_active_rule_disambiguation_v1
python -m pip install -e ../single_task_closed_loop_v1/environment/three_level_switchdoor_generator_v1
python -m pip install -e '../single_task_closed_loop_v1[experiment-b]'
python -m pip install -e '.[test]'
```

先复制并填写 runtime；`run_nonce` 必须在正式结果产生前登记：

```bash
cp config/runtime.example.json config/runtime.json
switchdoor-stage3 audit
switchdoor-stage3 freeze --runtime config/runtime.json --output artifacts/stage3_run
switchdoor-stage3 run \
  --freeze artifacts/stage3_run/stage3_freeze.json \
  --output artifacts/stage3_run
switchdoor-stage3 score \
  --freeze artifacts/stage3_run/stage3_freeze.json \
  --output artifacts/stage3_run
```

`run` 以 block 为原子工件；已完成 block 只能逐字节复核，不能覆盖。冻结 predictor 是确定性的，纯基础
设施中断可在相同 binding 下补齐缺失 block。模型非法输出/no-plan、fallback、action cap 和 episode
failure 必须保留在固定分母中。

## 有限回传

原始 trajectories、RGB、逐动作 trace、checkpoint 和日志留在服务器。唯一允许转达的正式结果是
scorer 自动生成的 `stage3_decision_capsule.json` 及其 SHA-256。它明确写明：服务器内部已对 raw 工件
深度重放；本地没有独立 raw replay。因此不能把 capsule 描述成“本地复算通过”。
