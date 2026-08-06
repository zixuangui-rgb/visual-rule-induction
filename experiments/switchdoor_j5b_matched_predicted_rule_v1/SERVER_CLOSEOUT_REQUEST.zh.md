# J5B 正式运行收尾与结果回传任务单

> 当前任务性质：正式 confirmation 已完成后的只读收尾。
>
> 新增模型调用：**0 次**。
>
> 新增训练：**0 次**。
>
> 原正式 `report.json`、`scored_records.jsonl` 和模型 responses：**不得修改或覆盖**。

## 1. 这次需要服务器帮助回答什么

J5B 的正式主结果已经由原协议产生。当前人工转述为：

```text
predicted_query_matched - observed_query_matched
= -0.04296875
95% CI [-0.0859375, -0.0078125]
```

上述数字只作寻找正确 run 的 sanity check，**服务器原始正式工件才是权威来源**。
如果原始 `report.json` 与这组转述不一致，请原样报告差异，不要修改任何文件去匹配
人工转述。

本次收尾只回答一个机制问题：

> 若原正式工件确认上述 estimate 和 CI，这约 4.3 个百分点的插入损失主要来自
> predicted evidence 相对于固定 decoder 的可解码性下降，还是来自冻结 LLM 面对
> predicted evidence 时更容易产生 invalid／truncated 输出，抑或两者同时存在？

若原工件不确认上述 estimate 和 CI，则以原工件为准重新表述这个机制问题，不沿用
“4.3个百分点”或“显著”这两个判断。

这是正式主结果之后的**描述性机制诊断**，不新增主假设、p 值或模型能力结论。

## 2. 首先找到并保护正式工件

请定位本次 formal confirmation 真正使用的下列8个上游运行工件，以及原运行产生的
2个评分工件，并保持原字节不变：

```text
artifacts/confirmation_evidence/evidence.jsonl
artifacts/confirmation_evidence/diagnostics.jsonl
artifacts/confirmation_evidence/receipt.json

artifacts/confirmation_panel/PANEL.json
artifacts/confirmation_panel/public/requests.jsonl
artifacts/confirmation_panel/scorer_only/request_index.jsonl

artifacts/confirmation_run/responses.jsonl
artifacts/confirmation_run/run_meta.json

artifacts/confirmation_report/report.json
artifacts/confirmation_report/scored_records.jsonl
```

服务器上的实际目录名可以不同；上面写的是逻辑角色和参考实现默认名称。请在回传说明
中记录真实路径和每个文件的 SHA-256。

8个上游工件和实际存在的原评分工件需要一并回传给用户，以便本地独立复核。若原评分
工件缺失，按第3节如实记录和重建。可以使用服务器方便的归档或工件传输方式，不要求
把可能较大的 raw responses 直接提交到公共 Git。不要回传任何凭证、未脱敏 runtime
secret 或认证信息。

如果服务器修改过 runtime adapter 或实验源码，还必须额外回传：

- 实际执行的 Git commit SHA；
- 本实验相关的 patch，或者修改后的相关文件（二选一即可）；
- 一段简短的环境适配和协议偏差说明。

若没有改动，只需记录执行 commit SHA 和“无协议偏差”。

## 3. 允许执行的完整性复核

使用既有 receipt、`PANEL.json`、`run_meta.json` 和包内审计逻辑确认：

- 协议、config、evidence、panel、requests、responses 的身份链一致；
- confirmation 含 64 个 root、每个 root 含 C0–C3；
- 两个条件各 256 条，共 512 条完整 response；
- 没有 runtime error、缺失、重复或被移出分母的 response；
- model binding、generation profile、request seed 和正式评分合同未改变；
- `performance_gate` 仍为 `null`。

重放 `score` 除上述8个上游运行工件外，还依赖当前 Git commit 中冻结的
`config/experiment.json`、`prompts/`、完整 `data/` 和 `upstream/` registry。它们已经属于
实验包，不是需要额外回传的服务器产物，但重放时不得替换或修改。

如果希望验证原评分，可以把已有 `score` 命令重放到一个**全新**目录。`score` 不会调用
模型；重放结果应与原评分逐项比较，不得覆盖原正式目录。

若原 `report.json` 或 `scored_records.jsonl` 确实缺失，不要伪装成原始工件。请记录缺失，
再使用上述8个上游运行工件和冻结实验包在新目录生成 `reconstructed_report`，并只与人工
转述做 sanity check。此时不能声称“与不存在的原评分逐项一致”。

除非用户另行授权，本次不要运行：

```text
run
export-evidence
build-panel
generate-data
```

也不要补写、修复、语义清洗或重试任何既有模型回答。

## 4. 必须完成的机制分析

### 4.1 两条件的正式端点分解

分别对 `predicted_query_matched` 和 `observed_query_matched` 报告：

- `root_macro_full_rule_exact`（正式主指标）；
- `sample_full_rule_exact`（样本级汇总；当前平衡设计下应与前者数值相同）；
- strict parse rate；
- truncation rate；
- `truncated_output` 数；
- `strict_json_invalid` 数；
- `strict_json_valid_semantic_wrong` 数；
- `strict_json_valid_semantic_exact` 数；
- `exact_given_valid`。

这些值应直接来自正式报告或由正式 `scored_records.jsonl` 复算，不能改变原评分规则。

### 4.2 固定 decoder 与 LLM 的交叉分解

这是当前人工摘要中缺失、但 J5B scorer 已经预注册的关键结果。每个条件必须报告：

- `fixed_decoder_exact`；
- `fixed_1_llm_1`；
- `fixed_1_llm_0`；
- `fixed_0_llm_1`；
- `fixed_0_llm_0`。

解释时注意：

- `fixed_1_llm_0` 表示相同 evidence 可被固定求解器正确解出，但 LLM 端点失败；
- `fixed_0_llm_1` 表示固定求解器与 LLM 不一致，不能自动判成 upstream 或 LLM 单方错误；
- 必须先报告 fixed-decoder exact 的精确差值和配对计数，不使用未定义的“明显下降”或
  “基本保持”阈值；
- observed 固定解码正确而 paired predicted 固定解码错误，直接记录为“相对于这个冻结
  fixed decoder 的上游可解码性损失”，不能外推成 latent 中绝对不存在规则信息；
- fixed decoder 配对结果不变、但 LLM 从对变错且伴随 invalid／truncation，只能记录为
  “evidence→LLM 接口或输出层损失”，不能据此断言唯一因果根因；
- 机制标签默认 `unresolved`。只有精确配对计数同时给出明确支持时，才可描述性标记为
  `upstream_loss`、`llm_output_loss` 或 `mixed`；这些标签不是新的统计检验结论。

### 4.3 两套配对表

以同一个 sample 的两条件为一对，分别生成：

1. LLM exact 的 `predicted × observed` 2×2 表；
2. fixed-decoder exact 的 `predicted × observed` 2×2 表。

第一张表可核对正式报告中的真实字段 `paired_sample_discordance`；第二张表和每个 root
四题平均差值需要从 `scored_records.jsonl` 派生。同时给出 root 差值分布。root 仍是正式
独立单位；这些机制表只是描述性分析，不把256条题目重新包装成独立统计样本。

### 4.4 Discordant cases

对以下两组配对不一致样本建立最小索引：

- predicted 错、observed 对；
- predicted 对、observed 错。

每行至少保留：

```text
sample_id
root_id
gold_rule_id
两条件 error_class
两条件 LLM exact
两条件 fixed_decoder_exact
两条件 truncated / output_tokens
可用时的 finish_reason
```

然后只读检查这些样本对应的原始 `raw_text`，归纳 invalid／truncation 的主要形态，例如
达到 token 上限、缺少 thinking 结束标记、空后缀、Markdown 包裹、JSON 前后带解释或字段
合同错误。分类只用于解释，不得回填正式答案或改变 exact。

如果现有 evidence 中有 low-level warning，也请描述 warning 与错误类型是否集中出现；
不要为得到好看的解释临时发明筛样规则。

## 5. 服务器需要产出的三份收尾文件

请在任意方便的输出目录生成以下三件内容，并与第2节的8个上游工件、实际存在的原评分
工件及任何明确标记的重建评分工件一起交还：

```text
j5b_closeout/closeout.json
j5b_closeout/discordant_cases.jsonl
j5b_closeout/CLOSEOUT.zh.md
```

### `closeout.json`

至少包含：

- 8个上游工件的真实路径和 SHA-256；
- 原2个评分工件各自的 `present` 状态；存在时记录路径和 SHA-256，缺失时记录原因；
- 若发生重建，记录 reconstructed 工件的路径和 SHA-256；
- 执行 commit、adapter／环境适配和协议偏差；
- 原正式 primary estimate 与 CI 的原样引用；若原评分工件缺失，则引用重建值并显式标为
  `reconstructed`；
- 第4.1至4.3节的全部汇总和分母闭合检查；
- 描述性机制判断及依据；标签为 `upstream_loss`、`llm_output_loss`、`mixed` 或
  `unresolved`，没有充分配对证据时必须使用 `unresolved`；
- 支持该结论的具体计数及尚不能回答的问题。

### `discordant_cases.jsonl`

保存第4.4节的最小个案索引。不要复制大段 raw model text；原文保留在正式
`responses.jsonl` 中。

### `CLOSEOUT.zh.md`

控制在一页左右，清楚区分：

1. 预先注册的正式主结果；
2. 预先注册的 fixed-decoder 和错误率二级指标；
3. 事后的 raw-output 形态检查，以及当前证据支持和不支持的解释；
4. `0 new model calls`、`0 training`，以及“原 formal report 保持不变”；若原报告缺失，
   则明确写成“original formal report absent; reconstructed report separately generated”。

## 6. 允许适配与禁止事项

服务器可以自主选择 Python／JSON 工具、CPU或GPU、依赖版本、容器、绝对路径、日志和
closeout 输出位置，也可以写一个独立只读汇总脚本。这里没有单卡、clean Git 或特定目录
硬门。

本次不得改变：

- 数据 split、seed、条件和配对；
- evidence、panel、responses、prompt、模型和 generation binding；
- strict parser、无效输出处理、固定分母；
- root-macro 主指标和 paired-root bootstrap；
- 原正式 report/scored records；
- 任何模型输出内容。

不需要回传 development 整套产物、模型权重、predictor/probe 物化副本、feature/latent
cache、虚拟环境、模型缓存、CUDA缓存、临时batch文件、截图或普通完整 stdout。

## 7. 完成标准

当且仅当以下条件满足时，本次服务器收尾完成：

1. 8个上游正式运行工件已经定位、校验并可回传；原2个评分工件也已回传，或者其缺失
   已被如实记录并生成明确标记的 `reconstructed_report`；
2. 三份 `j5b_closeout` 文件生成；
3. 所有条件、配对和四格表分母闭合；
4. 所有实际存在的原正式 point estimate、CI 和 response 均未改写；
5. fixed decoder 结果已被纳入机制判断；
6. 结论没有超出当前固定 SwitchDoor、双 `INTERACT`、冻结 predictor→probe→LLM
   工作点。
