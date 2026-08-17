# SwitchDoor Action-JEPA V4 Meta-Exploration

本包检验一件事：冻结 V3.3 及其低层控制链后，新训练的 `MetaExplorer` 能否学会一个
非确定性的视觉 context 先验，用更少真实动作完成首关探索，并把事实 belief 带到后续
四关。

```text
每关真实 LEVEL_START / 后继 RGB
→ 冻结 T7 pooled hidden 的 absolute + delta 特征
→ 可训练 DeltaEventEncoder + BeliefCalibrator + ExperimentSelector
→ 冻结 Predictor / Value / cycle-aware controller
→ 一个真实 primitive action
```

context 只改变任务族概率，不确定答案，也不改变按钮、门或移动规则。正式资格只来自
fresh confirmation 的 `C-Compose / canonical / predicted` 面板。完整解释见
`EXPERIMENT_PROTOCOL.zh.md`；所有固定值只以 `config/experiment.json` 为准；服务器
适配边界见 `CLAUDE.md`。

## 最短流程

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest

python3 -m switchdoor_action_jepa_v4 generate-data
python3 -m switchdoor_action_jepa_v4 verify-data

python3 -m switchdoor_action_jepa_v4 cache-features --help
python3 -m switchdoor_action_jepa_v4 train --help
python3 -m switchdoor_action_jepa_v4 select-baseline --help
python3 -m switchdoor_action_jepa_v4 confirm --help
```

后四步需要服务器上的 V-JEPA、V3.3 checkpoint grid 和完整 V3.3 confirmation report；
具体路径参数以各命令 `--help` 为准。`cache-features` 只缓存真实访问状态所需特征，不要求
提前物化全部 RGB。`select-baseline` 只读 selection 并冻结一个 winner receipt；`confirm`
必须读取该 receipt，不能重新选 baseline。

所有注册训练 seed、条件和 confirmation 行都要完整运行。低分、collapse 或未通过门是
有效结果，不允许据此删 root、补训、换 checkpoint、改 context 权重或改正式对手。

服务器可以适配依赖、V-JEPA loader、GPU 拓扑、microbatch、缓存、路径和调度方式；
不得改变信息边界、来源冻结、孪生权重、训练预算、数据隔离、动作分母、root/dyad
统计单位或资格规则。
