# 变更控制、恢复与失败处理

## 1. 为什么需要变更控制

服务器环境未知，安装和接口适配不可避免；但如果同时允许静默修改模型、数据、Prompt、训练和阈值，就无法知道 frozen 与 LoRA 的差异来自哪里。本文把修改分成三类，并规定恢复边界。

## 2. 三类变更

### 2.1 ENVIRONMENT_ADAPTATION

不改变科学含义的适配，例如：

- 路径、cache、日志和 scheduler；
- 与 CUDA 匹配的 Torch 构建；
- GPU ID、worker、并行 job 数；
- attention backend；
- micro batch/accumulation 的等价拆分；
- `single_gpu/explicit` device map、gradient checkpointing 与 `none/slurm` 启动封装；
- 官方 Qwen API 的参数名适配；
- 原子写入和文件权限实现。

处理方法：

1. 记录原因与 before/after；
2. 加入 `server.local.json` deviation 或运行 deviation；
3. 运行受影响测试；
4. 保存环境锁；
5. 继续同一 protocol。

只有 `server.schema.json` 的封闭白名单字段可以这样处理。当前 v3 审计
collator 实际只支持 `micro_batch_size=1`；其他拆分不是改配置即可生效，
必须先实现并测试等价 collator。

### 2.2 IMPLEMENTATION_BUG

代码没有实现已冻结合同，例如：

- executor 与 protocol 不一致；
- 脚下以外的开关也被触发；
- 静态对象重叠；
- 正式路径经过门/goal；
- 组内 final public state 或 PNG hash 不同；
- public manifest 泄漏 rule；
- trainer 可读 final；
- mask 覆盖 Prompt；
- parser 宽松修复；
- bootstrap 把 episode 当独立单位。

处理方法：

1. 在接触 final 前修复；
2. 增加回归测试；
3. 重建受影响数据/artifacts；
4. 重新计算 release signature；
5. 重跑所有受影响 gates。

若 bug 在 final 后发现，旧结果必须标记 invalid。修复后建立新 release 和新 final；不能把修复后的重跑伪装成同一次确认性运行。

### 2.3 SCIENTIFIC_PROTOCOL_CHANGE

会改变研究问题或比较的修改，例如：

- 换模型/revision、量化；
- 增加 JEPA 或训练视觉路径；
- 改规则、环境或动作；
- 改数据规模、split 或 seeds；
- 改 Prompt 科学内容；
- 改 LoRA 配方/target-policy；
- 改 controls、probes、指标、门槛；
- 允许 retry；
- 先训练后裸测。

处理方法：停止，写 `PROPOSED_PROTOCOL_V4.md`，等待明确审批。当前
`qwen35-9b-switchdoor-rgb-lora-thinking-ablation-v3` 不得被就地覆盖。

## 3. 真值源与交叉验证

- `config/protocol.json`：机器可读科学真值源；
- `src/switchdoor_mvp/world.py`：执行语义；
- Prompt/Schema/renderer：绑定的输入输出合同；
- tests：证明以上定义一致。

若 protocol 与 world.py 不一致，不采用“代码实际能跑就算对”或“文档写了就算对”的任一逻辑。Release 必须停止，修复到一致并用测试锁定。

## 4. Release signature

Release signature 至少绑定：

- protocol 与 Schema；
- Prompt；
- renderer；
- generator、world、parser、scorer、statistics 等实际科学源码逐文件
  SHA-256；
- dataset/split/final manifests；
- controls 和 probes；
- model/Processor revision、资产 manifest 与 interface hash；
- LoRA target、配方与 seeds；
- run order；
- 默认 `reference_adapter.py`，以及任何经过审批的环境 wrapper/helper 源文件。
- `SERVER_PREFLIGHT` 生成的稳定 environment lock；
- 最大 9-frame compatibility report；
- G0–G4（含 G3T）原始 evidence 与重算 attestation；
- preparation phase root/signature 和 FREEZE 前 receipts 的 binding。

Git commit/dirty 状态（若可得）写入 run manifest 作为审计元数据，不属于
release signature。Tests 是 freeze 前的验收证据，也不作为科学输入进入
签名。Environment lock 不同：它作为 source record 进入 release signature，
但只含稳定计算语义，不含节点 UUID/GPU 逻辑编号等动态身份。若依赖、driver、
GPU profile 或 runtime 配置变化，formal 模型路径会停止，不能静默跨锁运行。

Formal CLI 必须在 import adapter 以前完成 release schema/signature、全部
source record、prepared/model locks、当前 checkout 执行源码以及 adapter/
helper 绝对路径和 SHA-256 的现场复核。这样被替换的自定义 Python 代码不能在
验证前先执行 import side effect。

## 5. Stage receipt

每个 stage 的 receipt 至少包含：

```json
{
  "schema_version": 2,
  "protocol_id": "qwen35-9b-switchdoor-rgb-lora-thinking-ablation-v3",
  "stage": "STAGE_A_FROZEN",
  "status": "COMPLETED",
  "release_signature": "...",
  "started_at_utc": "...",
  "completed_at_utc": "...",
  "input_hashes": {},
  "output_records": {
    "predictions": {
      "kind": "file",
      "path": "stage_outputs/STAGE_A_FROZEN/predictions.jsonl",
      "sha256": "...",
      "size_bytes": 123
    }
  },
  "details": {
    "command": ["..."],
    "deviations": []
  },
  "receipt_sha256": "..."
}
```

Receipt 只能在全部必要文件原子写入后标记 `COMPLETED`。`output_records`
对普通文件记录相对 path/hash/size，对目录记录相对 path、tree hash、文件数
和总字节数；恢复时会现场复核。每个 completed stage 的 shared-state snapshot
也作为保留标签写入 output records。中途中断或 handler 失败不写伪完成
receipt，而是保留已有输出并生成不可静默覆盖的
`BLOCKER_REPORT.json`/`.md`。

## 6. Resume 规则

允许 resume 的条件：

- release signature 完全相同；
- 只从最后一个完整 `COMPLETED` stage 的边界恢复；
- 已完成 stage receipt 与 artifacts hashes 全部匹配；
- 当前已签名科学源码的逐文件 hash 与 release 相同；
- Git commit/dirty 审计元数据（若可得）与 run manifest 没有未解释差异；
- 没有删除 raw responses；
- 下一个 stage 的前置 gates 仍有效。

不允许：

- 修改协议后从旧 checkpoint 继续；
- 覆盖 completed stage；
- 从部分写入的 prediction file 跳过缺失条目；
- 为缺失正式请求自动 retry；
- 在一个 seed 的 optimizer state 上改 seed；
- 用不同 base revision 重载 adapter；
- 从训练 stage 的某个 optimizer step 续训。

若存在 active blocker，不能直接 `--resume`。只有 blocker 明确标为
recoverable、原因已经被审计修复时，才可调用 `resolve-blocker`：命令会把
JSON/Markdown blocker 移到不可覆盖的 `blockers/` 目录，并写带原始 hash、
resolution reason 和时间的记录。随后仍需显式 `--resume`；系统不会自动重试。

唯一不走 blocker resolution 的异常是 receipt 事务窗口：handler 和
shared-state snapshot 已完成，但进程在 receipt 提交前崩溃。显式
`--resume` 只接受“唯一下一 stage 恰好多一个合法 snapshot”这一形状；系统
把 orphan snapshot 与 active state 移入内容寻址的 `crash_recovery/`，写
`recovery_record.json`，恢复最后一个已 receipted state 后重跑该 stage。
任何缺失 completed snapshot、多个 extra、错误 stage、signature/schema
不符或 active state 第三种内容都拒绝恢复。该机制不能把 validity/gate
failure 变成 recoverable。

Blocker 的 `recoverable` 也不是“可改科学协议”的许可。Preparation 中的
preflight/model-compatibility/data 环境故障可以审计修复；formal 模型 stage
只有非 `StageBlocked` 的运行异常可从干净 stage 边界重跑。明确的 gate、
身份、环境锁、G5 判据或合同失败保持不可恢复，需新 release/协议或终止。

环境“修复”还要区分是否改变 stable environment lock。释放磁盘、恢复同一
cache 等不改变锁的外部故障，可在审计后按上述规则 resume；安装/升级包、
改变 CUDA/driver/GPU/runtime 会改变锁，旧 preparation 绝不可 resume。此时
把唯一 deviation ID 加入
`server.change_control.approved_environment_deviations`，保存新的 server
overlay，使用因此变化的 preparation signature 从 `SERVER_PREFLIGHT` 新开
一次运行。旧 phase 与 blocker 保留，不删除、不覆盖。

同一 phase root 同时只允许一个 writer。runner 使用 OS `flock`，并发的
第二个 CLI 必须立即失败；不得绕过锁或用两个 scheduler task 同时 resume。
异常退出会由 OS 释放锁，所以不能通过删除 `.phase.lock` 来“修复”并发问题。

## 7. 中断场景

### 7.1 生成数据中断

临时目录可删除并从固定 seed 重建。只有全部审计通过并原子发布的 prepared release 才可用于正式运行。

### 7.2 Stage A 中断

reasoning 未闭合、耗尽预算或有限答案无效是已预注册的模型输出失败，不属于
Stage A 中断：原始失败输出保存在诊断元数据中，评分字段强制为空；它们必须
生成固定分母内的错误行并继续，仍为零 retry。

若 CUDA/OOM、Processor/张量合同、模型资产、进程崩溃等基础设施问题发生在
部分 final 后，不得把它们记成模型答错，也不得静默只补剩余请求并称为无偏的
一次运行。每个已经完整结束的四 episode arm 都有独立、原子、append-only
journal；journal 仅供核查，明确不能评分或 resume。保留 partial attempt，
登记 blocker/protocol deviation。由负责人决定：

- 整个 Stage A 在新 run/release 上重新开始；或
- 终止并报告固定分母失败。

默认 fail closed。

### 7.3 G5 中断

G5 是训练管线测试。若是审计确认的可恢复环境中断，先归档 blocker，再从同一
base、固定 seed、相同 16 条和相同数据顺序从 step 0 重跑完整 stage。新输出
必须进入新的 immutable attempt 目录；旧 partial artifacts 不删除、不覆盖。
若是 200 steps 后仍未达到 16/16，这属于 G5 validity failure，不得 resolve
后再搜索配方。

### 7.4 Stage B 训练中断

当前 v3 不实现 optimizer/scheduler/RNG 的 step-level resume。若是审计确认
的可恢复环境中断，受影响 seed 必须从相同 base、seed、数据顺序和 step 0
重跑；新输出写入新的 immutable attempt 目录，保留旧 partial artifacts。
已完成并有有效 receipt 的整个 stage 不得重跑或覆盖。

### 7.5 Final evaluation 中断

与 Stage A 一样，正式 request 零 retry。保留所有已生成内容，登记 deviation，默认不静默补跑。

### 7.6 Preparation 与 report 的来源绑定

Freeze 会签名 `preparation_phase_binding.json`：真实 preparation root、
preparation signature、协议 stage 顺序，以及 FREEZE 前全部 completed
receipt 的路径/hash。Formal report 必须通过这份 binding 回到原 preparation
run，重验全部 receipts，并证明其 `FREEZE_RELEASE` receipt 精确绑定当前
release lock。不能通过相邻目录名推断来源，也不能把另一轮 preparation 的
receipt 拼接进 formal 报告。

## 8. 失败分类

| 类型 | 例子 | 是否是模型负结果 |
|---|---|---|
| Environment failure | CUDA、OOM、路径、scheduler | 否 |
| Implementation failure | executor、mask、parser、save/reload bug | 否 |
| Validity failure | G0–G5 未过、泄漏、Oracle 低 | 否 |
| Model negative result | Gates 全过但准确率低 | 是 |
| Protocol deviation | final retry、调参、样本变更 | 视严重性，通常使确认性结论无效 |

不要把前三类写成“模型不行”。也不要把有效负结果当作需要修掉的 bug。

## 9. Blocker report

无法继续时生成：

```text
BLOCKER_REPORT.md
```

至少写明：

- run/release；
- 当前 stage；
- 失败命令和原始错误；
- 已排除原因；
- 是否接触 final；
- 是否执行过 optimizer step；
- 对科学协议的潜在影响；
- 最小修复方案；
- 是否需要把当前 v3 判为 protocol deviation，或另行申请 v4 协议审批；
- 保留的 artifact 路径和 hash。

不得在 blocker 中泄露 secret/token。

## 10. Deviation 严重性

- `minor`：路径、worker 等无科学影响；
- `material_but_non_scientific`：attention backend/包版本变化，需等价性 smoke；
- `scientific`：改变协议，当前确认性结果不得继续；
- `post_final`：看到 final 后发生的任何影响输入、模型或评分的变化，默认最高风险。

最终报告要列出全部 deviation；“没有 deviation”也要明确写出。

## 11. 数据保护与清理

本实验数据是合成数据，没有用户隐私，但 final 标签隔离是实验有效性要求。清理时：

- 不删除 raw responses、manifests、receipts 或 hashes；
- cache 可以按服务器政策处理；
- 临时不完整目录可以在确认不是唯一证据后清理；
- completed release/runs 设为只读；
- 不把 `server.local.json`、token、scheduler secret 提交 Git。
