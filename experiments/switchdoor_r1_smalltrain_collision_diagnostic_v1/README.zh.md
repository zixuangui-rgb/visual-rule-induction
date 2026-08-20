# SwitchDoor R1D：16/32-root 记忆与输入碰撞诊断

这是 R1 正式得到 `no_reliable_rule_signal` 后的**诊断实验包**。它不修改 Adapter，而是先
回答两个更基础的问题：

```text
输入：父 R1 的冻结 train FeatureStore 与原 Adapter recipe
处理：全 train exact collision audit + nested 16/32-root 强记忆训练
输出：输入是否自相矛盾、tiny panel 是否学得住、失败集中在哪一层
用途：决定下一版该先改公开输入、Adapter/优化，还是泛化设计
```

机器事实只以 [`config/experiment.json`](config/experiment.json) 为准。完整解释见
[`EXPERIMENT_PROTOCOL.zh.md`](EXPERIMENT_PROTOCOL.zh.md)，服务器授权边界见
[`CLAUDE.md`](CLAUDE.md)。

## 它不会做什么

- 不生成新数据，只读取父 R1 train split；
- 不访问父 validation/confirmation tensor 或逐 row 结果；
- 不从父 R1 Adapter checkpoint 接着训练；
- 不改公开输入、Adapter、loss、optimizer 或 2048-update 预算；
- 不训练 blind/shuffled、Reader、decoder 或 planner；
- 不把 tiny-panel train fit 当作 fresh-root 泛化或 R1 重新通过。

## 核心设计

32-root panel 在父 train 的每个公开 stratum 中事前确定地选一个 root。16-root panel 是它
的嵌套子集，覆盖全部 topology×D4 cells，并让两个 palette 各占一半。root 选择只读取
manifest identity，不读取 target、feature 或任何模型分数。

训练网格为两个 tiers、三个冻结 Predictor lineages 和五个原 Adapter seeds，共 30 个
correct-rule jobs。每个 job 都 fresh initialize，固定运行 2048 updates；每一步看见该 tier
的完整 panel，因此每个 root 获得 2048 次曝光。两个 tiers 和全部 jobs 无论中间表现如何
都跑完。

一个 final job 只有在 mapping 和 response 的**每一个** strict rule pair 两个方向都正确，
并且所有 neutral pair/base 项都通过时才算记住。total loss、平均 S/J 和 decoder effect 不
能替代这个门。

exact collision audit 扫描父 train 的全部 4096 roots。它按真实有效 forward 构造 key；
MOVE 因为绕过 Adapter，统一写成 `BYPASS`，不能用无效的 rule 差异掩盖碰撞。near audit
只是一项可选描述，不进入最终状态。

## 安装与服务器入口

```bash
cd experiments/switchdoor_r1_smalltrain_collision_diagnostic_v1
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e ../switchdoor_r1_oracle_rule_context_adapter_v1
python3 -m pip install -e '.[test]'
cp config/runtime.example.json config/runtime.json
switchdoor-r1d --help
```

标准顺序以 CLI help 和 `CLAUDE.md` 为准，逻辑顺序固定为：

```text
validate parent/config
→ freeze nested root selection
→ audit all-train exact collisions
→ run all train16 jobs
→ run all train32 jobs
→ freeze all 30 terminal outcomes
→ evaluate every fixed-final checkpoint
→ aggregate the collision and overfit axes
```

推荐的参考入口如下：

```bash
switchdoor-r1d validate --runtime config/runtime.json
switchdoor-r1d select-roots --runtime config/runtime.json
switchdoor-r1d audit-collisions --runtime config/runtime.json
switchdoor-r1d train --runtime config/runtime.json --tier train16
switchdoor-r1d train --runtime config/runtime.json --tier train32
switchdoor-r1d freeze-checkpoints --runtime config/runtime.json
switchdoor-r1d evaluate --runtime config/runtime.json
switchdoor-r1d aggregate --runtime config/runtime.json
```

若服务器决定不承担可选 near sensitivity 的配对成本，只能在碰撞步骤显式加
`--skip-near`；命令会写出绑定同一 train FeatureStore 与 32-root panel 的
`descriptive_near_collision_unavailable` 工件，exact audit 与主状态机不受影响。

服务器可修改绝对路径、设备、加载包装、micro-batch、进程和调度方式。若为了显存拆分
full-panel gradient，必须保持每个 optimizer step 的完整 root-first 等权梯度，不能把
micro-batch 当成额外 optimizer steps。

## 如何读最终状态

- `exact_public_input_target_collision`：相同实际有效输入在父 train 中对应不同 target；
- `no_16_root_task_fit`：连极小训练面板也学不住，先查注入、容量、loss、optimizer 或实现；
- `capacity_or_optimization_scaling_limit`：16 稳定，32 不稳定；
- `partial_seed_lineage_or_factor_fit`：只有部分 seed、lineage 或 factor 学住；
- `robust_32_root_memorization`：32 roots 在强重复下也稳定学住，下一步再单独检查泛化、
  覆盖和归纳偏置。

完整状态有严格优先级；数值失败、nonmonotonic fit 与合同无效也有独立状态。无论得到哪种
性能结果，都不能直接接 Reader。exact collision 没发现也不证明公开输入充分；32 roots
记住也不证明 fresh roots 会工作。
