# 环境与数据合同

## 1. 环境不是“完整商业游戏”，但必须语义完备

Switch-Door 是为系统识别实验设计的最小可执行游戏。它不追求丰富内容，但必须拥有完整状态、合法动作、确定性状态转移、终止条件、RGB renderer、reset/replay 和独立 reference executor。

本实验中的“规则正确”不是由语言相似度判断，而是由 reference executor 在未见状态—动作上执行验证。

## 2. 静态世界

网格固定为 7×7，坐标为零起点：

- row 自上而下为 0–6；
- col 自左而右为 0–6；
- 边界全部是墙；
- 恰好一个红开关和一个蓝开关；
- 恰好一扇红门和一扇蓝门；
- 一个终点；
- 一个 agent 起点；
- 红蓝开关、红蓝门、终点五个静态对象的位置跨类型两两不重叠；
- 墙不能与开关、门或终点重叠；
- 诊断 episode 的 agent 起点必须位于一个开关上。

地图拓扑、对象位置、起点和动作模板属于 scenario shell，不能编码规则标签。

## 3. 动态状态

最小动态状态包含：

```json
{
  "agent": {"row": 3, "col": 2},
  "doors": {
    "red": "closed",
    "blue": "open"
  },
  "terminated": false
}
```

两扇门在 episode 开始时均为 `closed`。正式诊断路径必须避开门和 goal，因此四规则轨迹都不终止，并且移动不会因规则决定的门状态而产生分叉。生成器不得在终止后继续产生动作；若通用 executor 需要定义终止后调用，必须是确定性行为并有单元测试，但它不进入正式 history。

## 4. 动作与转移

动作词表只有：

```text
MOVE_UP
MOVE_DOWN
MOVE_LEFT
MOVE_RIGHT
INTERACT
```

### 4.1 移动

合法移动把 agent 移到相邻格。以下情况移动为确定性 no-op：

- 越过网格边界；
- 目标格为墙；
- 目标格为关闭的门。

打开的门允许通过。agent 到达终点时 `terminated=true`。

### 4.2 交互

`INTERACT` 只检查 agent 当前脚下是否有开关：

- 脚下有红/蓝开关：根据隐藏规则更新目标门；
- 脚下没有开关：确定性 no-op。

动作文字永远只写 `INTERACT`，不能写“按红开关”等泄漏对象身份的信息。对象身份只能从 RGB 或 Oracle 状态中获得。

## 5. 四种隐藏规则

```text
C0 = same_color + open_only
C1 = same_color + toggle
C2 = cross_color + open_only
C3 = cross_color + toggle
```

目标门：

```text
same_color: red→red, blue→blue
cross_color: red→blue, blue→red
```

门响应：

```text
open_only: closed→open, open→open
toggle:    closed→open, open→closed
```

四种配置必须由同一个 executor 实现，通过参数控制；禁止为不同配置复制四套容易漂移的转移代码。

## 6. History 模板

协议冻结三类模板：

| 模板 | 第一开关触发 | 第二开关触发 |
|---|---:|---:|
| `first3_second1` | 3 | 1 |
| `first1_second3` | 1 | 3 |
| `first3_second3` | 3 | 3 |

总动作必须在 5–8 之间，当前三个模板实际产生 5 或 7 个动作，移动动作也计入。生成器应选择两个开关相邻、且这一步不经过门或 goal 的 shell；这样第一组交互、一次移动和第二组交互形成固定的 5 或 7 动作 history。

奇数次触发、同一无终止路径与两个开关都被触发，共同确保四种规则结束时具有完全相同的 public state：agent 位置、红蓝门状态和 terminated 都相同。最终 PNG 也必须字节一致、SHA-256 相同。该强约束防止最后一帧直接编码规则；模板本身仍不替代四规则穷举的可辨识性证明。

## 7. Scenario group 生成

每个 group 的生成顺序应为：

1. 用 master seed 生成一个不带规则的 world shell；
2. 选择并记录 history template；
3. 构造同一动作序列；
4. 分别用 C0–C3 从相同初态执行；
5. 保存每一步符号状态；
6. 用同一 renderer 逐帧渲染；
7. 运行唯一可辨识、最终 public state/PNG hash 一致、replay 和泄漏审计；
8. 任一配置失败则拒绝整个 group；
9. 为通过的 group 分配 opaque IDs；
10. 按 group 写入预先确定的 split。

规则配置不能参与 shell 采样、layout、renderer 或 ID 生成。

## 8. 可辨识性证明

对 observed history \(H=(s_0,a_0,s_1,\ldots,a_{T-1},s_T)\)，使用相同 \(s_0\) 和动作分别重放四个规则：

```text
compatible_rules(H)
  = {C | replay(C, s0, actions) == complete_state_trace}
```

保留条件为：

```text
len(compatible_rules(H)) == 1
```

比较必须覆盖完整符号 trace，而不仅是终帧。要求全部 464 条正式 episode 100% 通过。若 RGB renderer 不能区分某些符号差异，还需额外审计渲染后 frame hashes/像素差异，确保用于判断两个字段的关键状态变化在图像中可见。

## 9. Renderer 合同

`config/renderer.json` 冻结：

- 448×448；
- 7×7，每格 64 像素；
- RGB lossless PNG；
- 固定 palette；
- 无文字 overlay；
- 无嵌入 metadata；
- closed door 为实心彩色门板与黑色栅条；
- open door 为彩色框和透明/地板色中心；
- switch 为彩色地面圆；
- agent 为黄色菱形和深色描边；
- goal 为绿色内方块。

同一符号状态和 renderer 配置必须产生字节一致的 PNG hash。保存时必须显式清除软件、时间、seed 等 metadata。

Renderer 只能在 G3 calibration 阶段调整。一旦冻结，所有 split 必须重新由同一版本渲染；不能只重绘 final。

## 10. 数据切分

固定 group 数：

```text
calibration 4
train       64
dev        16
final       32
```

以下 key 必须跨 split 不相交：

- `scenario_group_id`；
- `shell_sha256`；
- `layout_sha256`；
- `initial_state_sha256`。

`template_name`、移动方向、第一开关颜色和 `action_trace_sha256` 允许跨 split 重复，也无需强制唯一：本任务只有少量预定义动作模板，要求动作 trace 跨 split 唯一既不现实也没有科学必要。这些 nuisance factors 依靠每个 scenario group 同时包含 C0–C3 而与标签严格配平。

真正要求跨 split 不相交的是上面的 group/shell/layout/initial-state 身份。不得把“允许动作模板重复”误解为允许同一个 scenario shell 跨 split 复制。

## 11. 公开、训练与评分边界

### 11.1 Public

模型 runner 可以读取：

```json
{
  "schema_version": "switchdoor-rgb-v2",
  "episode_id": "opaque-token",
  "input": {
    "frame_paths": ["opaque/000.png", "opaque/001.png"],
    "actions": ["INTERACT"]
  }
}
```

Public 记录不得包含 group、split、规则、seed、symbolic trace 或 private probe。

### 11.2 Trainer-only

LoRA trainer 只在 train/dev 额外读取：

```json
{
  "episode_id": "opaque-token",
  "target": {
    "switch_mapping": "same_color",
    "door_response": "toggle"
  }
}
```

Trainer 不得读取 final labels。

### 11.3 Scorer-only

Scorer/auditor 可以读取：

- scenario group；
- split；
- rule config 和 ground truth；
- world spec；
- actions；
- 完整 symbolic trace；
- template；
- private probes；
- generation seeds 与 content hashes。

这些字段不能进入 RGB Prompt。日志需要证明运行时实际权限边界，而不是只靠目录命名。

## 12. 文件和目录建议

服务器先生成按数据语义寻址的 prepared dataset：

```text
prepared/switchdoor-v2-<semantic_hash_prefix>/
├── locks/
│   ├── config/
│   └── prompts/
├── public/
│   ├── frames/
│   ├── control_assets/
│   ├── perception/
│   ├── temporal/
│   └── manifests/{calibration,train,dev,final,perception,temporal}.jsonl
├── trainer_only/
│   ├── labels/{train,dev}.jsonl
│   ├── group_membership/{train,dev}.jsonl
│   ├── g5_tiny_labels.jsonl
│   └── g5_tiny_selection.json
├── scorer_only/
│   ├── labels/
│   ├── episodes/
│   ├── private_probes/
│   └── frame_integrity.jsonl
├── controls/
│   ├── oracle/
│   ├── final_control_plan.jsonl
│   └── rule_use_subset.jsonl
├── audits/
└── manifests/
    ├── final_run_order.json
    ├── dataset_manifest.json
    └── artifact_manifest.json
```

这里的 `switchdoor-v2-*` 是 prepared data artifact 的 schema/dataset-ID
前缀，沿用可解性修复后的数据格式；它不表示当前科学协议仍是 v2。当前正式
协议是 `qwen35-9b-switchdoor-rgb-lora-thinking-ablation-v3`，其 release
必须重新绑定当前 protocol、模型、接口、prepared tree 和运行证据。

这里的 `dataset_id`/semantic hash 只绑定数据生成语义和 prepared artifacts，
不是 formal release signature。后者还必须绑定实际模型/Processor interface、
LoRA target lock、稳定 environment/compatibility evidence、G0–G4（含 G3T）evidence、
adapter/helper 源码、原 preparation phase/receipts binding 和其他科学输入，
只能在 `FREEZE_RELEASE` 阶段形成。上图对应当前 v3 使用的 v2 prepared
artifact schema；若服务器只做环境适配却改变了内部文件名，必须同步
manifest 与本文，并证明访问边界和 hash 关系没有改变。

每次生成或复用 prepared tree，审计还必须将当前 checkout 的 13 份
protocol/lock/renderer/schema/provenance/prompt 输入，与 `locks/` 下副本及
`dataset_manifest.json.scientific_input_hashes` 三方逐字节核对。只匹配
`protocol_id`、目录名或 manifest 自报哈希不构成可复用证据。

## 13. Controls 的数据合同

所有 control 从同一 final 派生：

- `normal_rgb`：正确 frames 与动作；
- `oracle_symbolic`：无损 symbolic states 与正确动作，不含答案；
- `blank_image`：相同尺寸空白图替换每帧，动作保留；
- `final_frame_only`：只保留最终 RGB，不提供先前帧和动作 history；
- `action_shuffle`：帧顺序保持，transition slot 的动作被非恒等 corruption；
- `cross_episode`：history 换成同 split、不同真值规则、风格匹配的 donor。

Action-shuffle 必须至少改变两个 transition slot。若重复 token 导致置换后序列不变，必须使用冻结 donor trace。Cross-episode 在 group 层面一对一 derangement，每个 donor 只使用一次，且 donor 规则不同。两个 donor map 都在 final 前冻结。

Action-shuffle 保留为动作依赖诊断，不进入 Frozen/LoRA 的 15 个百分点强负对照硬门。原因是完整帧差本身可能揭示交互造成的状态变化，即使动作文字被错配，模型仍可能从视觉序列得到部分有效证据。

`manifests/final_run_order.json` 使用 `run_order=2026072407` 冻结 32 个
scenario-group block 的顺序；每个 block 内四配置通过确定性轮转平衡 C0–C3
的时序槽位。`public/final`、scorer records、Oracle 和五种派生 control 必须
沿用同一 episode 顺序，不能按 condition 或 checkpoint 重新排序。

## 14. Private probes

每条 episode 固定 4 个 scorer-only 状态—动作探针。探针集合必须：

- 包含区分 same/cross 的交互；
- 包含区分 open_only/toggle 的重复触发状态；
- 使四规则 behavior signature 两两可区分；
- 不出现在可见 history；
- 在生成时由 ground-truth executor 验证。

这里的“不出现”有唯一机器定义：

```text
transition_input_signature_v2 =
SHA256(canonical_json({
  schema_version: "switchdoor-transition-input-v2",
  world_spec,
  before_state,
  action
}))
```

对可见 history 的每个 `(s_i, a_i)` 计算 signature；每个 private probe 的
signature 必须与该集合完全不相交。signature 不包含 gold rule 或
expected-next-state。before state 必须可达、未终止，动作必须是在开关上的
`INTERACT`，并且至少两条规则产生不同结果。选择器穷举四探针子集，要求任意
两规则至少分离 2/4、任意错误规则最多答对 2/4。生成和落盘 G2 审计都必须
验证 `overlap=0`、`duplicate=0`、可达性、规则敏感性、gold executor 一致
和四规则两两可分。

4 个 probe 是同一 episode 内的重复测量。先求 episode score，再平均同
scenario group 的四配置；统计和 bootstrap 单位仍是 scenario group，不能
把 probes 当成独立样本。

## 15. Rule-use subset

从 final 预先选定 16 条 episode：

- 来自 16 个不同 scenario group；
- 每种配置 4 条；
- 对每条构造未见 symbolic state/action；
- Wrong-rule 只错一个字段，且 executor 证明该错误会改变 next state。

这一 subset 只能诊断 Qwen 是否会利用显式规则，不参与 LoRA 训练或 checkpoint 选择。
“未见”的 signature 定义与 private probe 完全相同。每条 scorer-only row
保存该 signature 和 `history_disjoint=true`，G2 从落盘 episode history
重新计算；16 条中的任意一条 overlap 都阻断 freeze。

## 16. 数据审计最小清单

- [ ] group 数和 episode 数精确；
- [ ] 每 group 恰好 C0–C3；
- [ ] 四配置在每 split 严格平衡；
- [ ] actions 数量为 5–8，当前模板实际为 5 或 7，frames 数量为 actions+1；
- [ ] 初始两门关闭；
- [ ] 路径不经过门或 goal，四规则均不终止；
- [ ] 最终完整 public state 和最终 PNG hash 在组内四规则一致；
- [ ] 所有 history 唯一可辨识；
- [ ] 同 seed 状态和 PNG hash 可复现；
- [ ] public/private/trainer 权限边界通过测试；
- [ ] 文件名、路径、PNG metadata、Prompt 均无标签泄漏；
- [ ] split disjoint keys 无交叉；
- [ ] controls corruption 和 donor map 有效；
- [ ] private probes 两两区分四规则；
- [ ] 464 条 episode 的 1,856 个 private probes 均为 signature overlap=0、
  duplicate=0；
- [ ] rule-use subset 满足 16 组、4/config；
- [ ] 16 条 rule-use transition 与各自 history 的 signature overlap=0；
- [ ] manifest、代码、Prompt、renderer、model revision、environment/
  compatibility evidence 与 preparation binding 均进入 release signature。
