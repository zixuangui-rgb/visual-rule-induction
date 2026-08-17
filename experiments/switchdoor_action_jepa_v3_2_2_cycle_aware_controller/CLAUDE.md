# 服务器执行交接

先完整阅读 `EXPERIMENT_PROTOCOL.zh.md`，再读取唯一机器事实源
`config/experiment.json`。本包是 confirmation-only 控制器资格实验，没有训练或模型
选择阶段。

## 不可静默改变

- fresh confirmation root、生成 seed、D4 排除、孪生合同和独立统计单位；
- V3.2.1 selection receipt 必须锁定 `t7_repaired`，五个 reader checkpoint 与五个
  V3.2 Predictor/DualTargetValue checkpoint 必须按 seed 一一绑定；
- V-JEPA、reader、Predictor、DualTargetValue、residual scale 全程冻结；
- 唯一处理是 `controller={greedy, cycle_aware}`，不能修改动作分数；
- cycle memory 的 frame ID、最少执行次数优先、分数和平局规则、只记录真实执行动作、
  每次运行清空等全部语义；
- 六个 belief condition、两个 successor mode、严格配对网格、action cap 和固定分母；
- root/dyad bootstrap、主比较、全部资格门、LOSO 和状态判定顺序；
- 不得看过 fresh 结果后补训、调阈值、换 reader、改 controller 或选择性重跑。

改变任一项都必须停止并记录为协议偏差，不能继续沿用 V3.2.2 名称。低分、超时或
模型失败是实验结果，不是删样本理由。

## 可根据服务器环境调整

可以适配 Python/CUDA/PyTorch、V-JEPA loader、设备与并行、mixed precision、batch、
缓存与输出路径、Slurm/容器，以及不改变输入、冻结状态、episode 顺序语义或评分的
性能实现。不要因路径或 GPU 型号与开发机不同而停止。

## 执行要求

1. 验证 source config、selection receipt、旧 confirmation reader 门与全部 checkpoint；
2. 生成并验证 fresh confirmation，确认与五个前序 layout bank 的 D4 overlap 为零；
3. 缓存所需 V-JEPA latent，并把 receipt 绑定到全部冻结工件；
4. 在 fresh WIN frames 上运行冻结 T7 分类；
5. 完整运行配置中的严格配对闭环网格；
6. 从注册分类行重建 belief 来源，并按注册 layout/target 逐动作重放每条 episode；
7. 验证运行前后所有冻结参数 hash 一致；
8. 计算主比较、机制门、routing-goal reach、bootstrap、LOSO 与诊断；
9. 写出一个完整 confirmation report，不覆盖已有文件。

必须保留逐分类行、逐 episode 行、模型/数据 receipt、冻结状态、完整性计数、资格门、
graph ceiling、循环率和失败阶段。诊断不得改变资格结论。

完成后除报告路径和 SHA256 外，只需在终端打印一个简短结论块：

```text
=== V3.2.2 FINAL DECISION ===
运行有效：PASS / FAIL
主比较 cycle-aware - greedy：估计值与 95% CI
fresh T7 twin gate：估计值与 95% CI
关键机制门：逐项 PASS / FAIL
LOSO：PASS / FAIL
最终状态：注册状态之一
主要失败（若有）：一行
是否进入 V3.3：YES / NO
依据：一行
=== END ===
```

若全部门通过，下一步只能把冻结 T7 的两维 logits 与同一个 cycle-aware selector 接入
V3.3；本包本身不得开始 V3.3 或宣称已经具备历史推理能力。
