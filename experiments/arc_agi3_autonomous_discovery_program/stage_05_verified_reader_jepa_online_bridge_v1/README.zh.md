# Stage 5：Verified Reader → JEPA 在线桥接

本实验包把两个已经冻结的组件接到同一条可审计链路中：

```text
真实 RGB/动作
→ factual event ledger
→ 冻结 Qwen Rule Reader
→ strict parser + evidence verifier
→ typed rule 或 UNKNOWN
→ 冻结 Stage 4B P0/V2（conditioned 或 paired blind）
→ 一步动作代价
```

唯一正式问题是：在延迟、无信息干扰之后获得新的真实反馈时，verified Reader rule 是否能
相对 paired blind 降低冻结 JEPA 的 post-feedback primitive action cost。

## 包内边界

- Delayed 是唯一正式行为面板；64 个 fresh L3 canonical roots 是唯一独立实验单位，每个
  root 只取一个预注册 Stage4B-qualified decision cell；
- Bridge 只做登记的 6-cell interface census，`promotion_eligible=false`，不提供正式泛化证据；
- 四臂是 `oracle_rule_from_start_jepa`、`exact_online_event_jepa`、
  `qwen_online_verified_jepa` 和 `reader_output_blocked_blind_jepa`；
- Qwen3.5-9B + Experiment A LoRA seeds 0/1/2 全部冻结；
- Stage 4B P0/V2 与 6 个 JEPA stacks 全部冻结；
- `UNKNOWN`、拒绝、格式错或 timeout 始终使用同 stack 的 paired blind；
- 四臂共享真实 acquisition；verified token 随后在相同 mapping 下传入独立登记的 L3
  counterfactual decision cell，JEPA 不负责选择 probe；
- JEPA 只选择一次 first action，后续 completion cost 由 evaluator-private deterministic
  exact scorer 计算，不做递归 JEPA rollout；
- 没有任何训练，也不因性能差提前停止。

完整科学合同见 `EXPERIMENT_PROTOCOL.zh.md`。所有机器可判定数字、种子、枚举、分母、
penalty、随机化和 result-state 规则只来自 `config/experiment.json`，文档不是第二份配置。

## 最短执行顺序

1. 安装本包与测试依赖，运行核心测试；
2. 复制 runtime 示例并绑定 Protocol C freeze、score 与 completion confirmation receipt、
   服务器上的三个 Reader adapters、Stage 4B selection receipt、6 组 conditioned/blind
   checkpoints、readouts，以及一个持久的绝对
   `execution_state_root`；
3. 运行 design audit，确认 fresh-root 排除、history grounding、固定分母与输入防火墙；
4. 用 `run-bridge-acquisitions` 完成 Bridge acquisitions，并同时写出冻结 Reader 的逐调用
   execution receipt；将它传给 `run-bridge-decisions --reader-execution`，并写出 JEPA
   decision execution receipt；
5. 用 `run-acquisitions` 完成 delayed acquisitions 及其 Reader execution receipt；将它传给
   `run-decisions --reader-execution`，并写出 JEPA decision execution receipt；
6. 复制填写 `config/execution_audit.example.json`，再用 `score` 绑定 execution audit 与两个
   Reader receipts、两个 decision receipts，独立重放 Bridge 和 delayed，写出 bridge score、
   formal score 与有限 capsule。

全部参数以 `switchdoor-stage5 <子命令> --help` 与 `config/runtime.example.json` 为准。服务器可以
修改模型加载、CUDA、批处理、Slurm 和路径，但不得改变科学配置；详细边界见 `CLAUDE.md`。

```bash
uv sync --extra reader --extra test
uv run pytest
```

参考 CLI（路径可由服务器适配）：

```bash
uv run switchdoor-stage5 validate-binding --runtime runtime.json
uv run switchdoor-stage5 audit-design --deep
uv run switchdoor-stage5 run-bridge-acquisitions --runtime runtime.json --output artifacts/bridge-acquisitions.jsonl --execution-receipt-output artifacts/bridge-reader-execution.json
uv run switchdoor-stage5 run-bridge-decisions --runtime runtime.json --acquisitions artifacts/bridge-acquisitions.jsonl --reader-execution artifacts/bridge-reader-execution.json --output artifacts/bridge-decisions.jsonl --execution-receipt-output artifacts/bridge-decision-execution.json
uv run switchdoor-stage5 run-acquisitions --runtime runtime.json --output artifacts/formal-acquisitions.jsonl --execution-receipt-output artifacts/formal-reader-execution.json
uv run switchdoor-stage5 run-decisions --runtime runtime.json --acquisitions artifacts/formal-acquisitions.jsonl --reader-execution artifacts/formal-reader-execution.json --output artifacts/formal-decisions.jsonl --execution-receipt-output artifacts/formal-decision-execution.json
uv run switchdoor-stage5 score --runtime runtime.json --execution-audit execution-audit.json --bridge-acquisitions artifacts/bridge-acquisitions.jsonl --bridge-reader-execution artifacts/bridge-reader-execution.json --bridge-decisions artifacts/bridge-decisions.jsonl --bridge-decision-execution artifacts/bridge-decision-execution.json --bridge-score-output artifacts/bridge-score.json --acquisitions artifacts/formal-acquisitions.jsonl --reader-execution artifacts/formal-reader-execution.json --decisions artifacts/formal-decisions.jsonl --decision-execution artifacts/formal-decision-execution.json --score-output artifacts/formal-score.json --capsule-output artifacts/result-capsule.json
```

四个模型执行命令会在 runtime 中必填的持久绝对路径 `execution_state_root` 下确定性维护两个
隐藏 journal：
`.switchdoor-stage5-reader-query-journal-v1/` 与
`.switchdoor-stage5-decision-journal-v1/`。复制或移动 runtime 文件不会改变该状态根；恢复时不得
修改它。已经 finalized 的 key 只能复用首次保存的原始 bytes/decision row；已经 claim 但未
finalized 的 key 必须报告 unresolved infrastructure incident 并停止，禁止再次调用模型；只有
从未 claim 的 key 才能新执行。Scorer 会逐 leaf 核对两类 journal，而不只相信 sidecar receipt。
这些目录包含受限数据，只能留在服务器，已被本包 `.gitignore` 排除，禁止提交或回传。

输入 token budget 由三个实际 adapter 目录中的 tokenizer 分别计算；同一 prompt 的 token IDs
必须三者完全一致，不能用另一个 base tokenizer 的近似计数替代；正式 scorer 会在加载 JEPA
前重新计算并逐调用核对 acquisition 中的 token count。

## 必须保留在服务器的内容

raw events、prompts、Reader 原始输出、root/cell IDs、RGB、latents、checkpoints、路径、日志和
bootstrap draws，以及两个隐藏执行 journal 均不得回传。只转达 `RESULT_CAPSULE.zh.md`
规定的有限 scorer capsule、简短环境摘要和偏差数量。

独立重放以 action、route、rule、status 和真实 cost 完全一致为科学门；合法设备间的有限
score 漂移、bitwise row 数和 predicted-successor hash 只进入诊断，不设事后容差门。V-JEPA
输出在进入 Stage 4B 前严格经过已登记的 float16 cache round-trip，再转为 float32。

## 结论上限

完整阳性只说明：在本协议的 closed two-rule SwitchDoor 中，从登记 diagnostic acquisition
得到的 verified Qwen rule，在同 mapping 的独立 fresh L3 counterfactual cell 上改善了冻结
Stage 4B JEPA 的一步动作决策。两处并非物理连续轨迹；它不证明 raw-RGB 规则发现、跨关导航、
开放规则 belief、LLM/JEPA 主动选 probe、递归世界模型、端到端联合训练或 ARC 通用能力。
