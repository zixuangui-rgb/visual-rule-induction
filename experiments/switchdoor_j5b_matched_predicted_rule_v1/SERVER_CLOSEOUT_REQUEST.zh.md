# J5B 服务器单文档收尾与结果回传任务单

> 当前任务：对已经完成的 J5B confirmation 做只读收尾。
>
> 新增模型调用：**0 次**。
>
> 新增训练：**0 次**。
>
> 交给用户的最终产物：**仅一个 Markdown 文件**。
>
> 不需要也不允许服务器向 Git 仓库 push 结果。

## 1. 目的

服务器可以在本地读取正式运行工件、编写临时分析脚本并自主检查结果，但最终必须把
用户需要手动传回的全部信息收敛到：

```text
J5B_CLOSEOUT_RETURN.zh.md
```

不要要求用户同时传回 JSON、JSONL、压缩包、模型权重或其他附件。原始工件继续留在
服务器上且不得修改；最终 Markdown 通过来源路径、SHA-256、精确统计表和必要的短输出
摘录记录证据。

这种单文档交接足以支持当前的结果解释和下一步决策，但不能替代拿到原始工件后的
逐字节独立重评分。请在最终文档中明确保留这条证据边界。

当前人工转述的主结果为：

```text
predicted_query_matched - observed_query_matched
= -0.04296875
95% CI [-0.0859375, -0.0078125]
```

它只用于寻找正确 run。服务器原始正式工件才是权威来源。若二者不一致，必须原样报告
差异，不能修改原工件或分析结果去迎合人工转述。

若原正式工件确认上述结果，本次机制问题是：

> 这约 4.3 个百分点的 predictor 插入损失，来自 predicted evidence 相对于固定 decoder
> 的可解码性下降、冻结 LLM 面对 predicted evidence 时的接口／输出失败，还是两者都有？

若原工件不确认上述 estimate 和 CI，则以原工件为准重新表述问题，不沿用“4.3个百分点”
或“显著”这两个判断。

## 2. 在服务器本地定位的证据

请定位正式 confirmation 真正使用的下列8个上游运行工件和2个评分工件：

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

实际目录名可以不同。它们是服务器分析输入，不是需要手动传回的附件。最终 Markdown
必须为每个逻辑工件记录：

```text
logical_role | present | server_relative_path | byte_size | sha256 | note
```

路径使用相对于实验根目录的路径；若只能记录绝对路径，必须把机器前缀替换为
`<SERVER_ROOT>`。不要暴露用户名、挂载点、凭证、认证信息、未脱敏 runtime secret 或
完整服务器环境变量。

若 runtime adapter 或实验源码被修改，最终 Markdown 还需记录：

- 实际执行的 Git commit SHA；
- 与本实验有关的修改文件和修改目的；
- runtime adapter 的 `module:callable`、实现文件或包版本及 SHA-256；无法取得时写
  `UNKNOWN` 并说明原因；
- 是否改变科学合同；
- 环境适配和协议偏差。

不需要粘贴整份 diff。若没有改动，记录执行 commit SHA 和“无协议偏差”。

## 3. 允许执行的只读复核

使用 receipt、`PANEL.json`、`run_meta.json` 和包内审计逻辑确认：

- 协议、config、evidence、panel、requests、responses 的身份链一致；
- confirmation 含64个 root，每个 root 恰含 C0–C3；
- 两个条件各256条，共512条完整 response；
- 没有 runtime error、缺失、重复或被移出分母的 response；
- model binding、generation profile、request seed 和正式评分合同未改变；
- `performance_gate` 为 `null`。

重放 `score` 还依赖原 formal run 使用的 commit、相关未提交修改，以及其中冻结的
`config/experiment.json`、`prompts/`、完整 `data/` 和 `upstream/` registry。它们不需要
写入最终 Markdown，但重放时不得替换或修改。

若希望验证原评分，可以把已有 `score` 命令重放到服务器上的全新临时目录。`score`
不会调用模型。若原评分工件存在，重放值应与其逐项比较，不能覆盖原正式目录。

若原 `report.json` 或 `scored_records.jsonl` 确实缺失，请在最终 Markdown 中记录缺失，再
使用8个上游运行工件和冻结实验包生成单独的 `reconstructed_report`。最终文档必须把
重建值标为 `reconstructed`；不能声称它来自不存在的原评分文件。若无法恢复原 formal
run 的确切 commit 和相关修改，只能标为 `reconstructed_under_different_code_state`，不能
把它描述成对原评分的逐项复现。

本次不得运行：

```text
run
export-evidence
build-panel
generate-data
```

也不得补写、清洗、重试或修改任何既有模型回答。

## 4. 必须完成的分析

### 4.1 正式端点

分别对 `predicted_query_matched` 和 `observed_query_matched` 报告：

- `root_macro_full_rule_exact`，即正式主指标；
- `sample_full_rule_exact`；
- `strict_parse_rate`；
- `truncation_rate`；
- `truncated_output` 数；
- `strict_json_invalid` 数；
- `strict_json_valid_semantic_wrong` 数；
- `strict_json_valid_semantic_exact` 数；
- `exact_given_valid`。

当前平衡设计下两个 exact 汇总应相同，但仍须分别列出并核对。全部值必须来自原正式报告
或由正式 `scored_records.jsonl` 复算，不能改变 parser、分母或评分规则。

### 4.2 固定 decoder 与 LLM 交叉分解

每个条件报告：

- `fixed_decoder_exact`；
- `fixed_1_llm_1`；
- `fixed_1_llm_0`；
- `fixed_0_llm_1`；
- `fixed_0_llm_0`。

必须报告精确差值和配对计数，不使用没有定义阈值的“明显下降”或“基本保持”。

- observed 固定解码正确而 paired predicted 固定解码错误，只能称为“相对于这个冻结
  fixed decoder 的上游可解码性损失”，不能外推成 latent 绝对不存在规则信息。
- fixed decoder 配对结果不变，但 LLM 从对变错且伴随 invalid／truncation，只能称为
  “evidence→LLM 接口或输出层损失”，不能据此断言唯一根因。
- `fixed_0_llm_1` 不能自动归因给 upstream 或 LLM 任意一方。

机制标签默认 `unresolved`。只有精确配对计数给出直接支持时，才可作描述性标记：
`upstream_loss`、`llm_output_loss` 或 `mixed`。它不是新的统计检验。

### 4.3 配对结构

以同一 `sample_id` 的两个条件为一对，给出：

1. LLM exact 的 `predicted × observed` 2×2 表；
2. fixed-decoder exact 的 `predicted × observed` 2×2 表；
3. 64个 root 的四题平均差值频数表，以及 min、median、mean、max。

第一张表应核对正式报告中的真实字段 `paired_sample_discordance`。第二张表和 root 差值
分布由 `scored_records.jsonl` 派生。root 是正式独立单位；不要把256道题重新当成256个
独立统计样本，不要新增 p 值。

### 4.4 全体失败形态与配对不一致样本

先对全部512条 response 按条件汇总：

- error class；
- finish reason；
- available output-token count；
- invalid／truncated 的原始输出形态分类；
- 每种形态的样本数。

该汇总必须覆盖 both-wrong 等 concordant pair，不能只检查 discordant pair。最终 Markdown
不需要粘贴全部失败原文；每个主要失败形态给少量代表性安全摘录即可。

列出全部两类 discordant pair：

- predicted 错、observed 对；
- predicted 对、observed 错。

每个样本在最终 Markdown 中占一行，至少包含：

```text
sample_id
root_id
gold_rule_id
两条件 error_class
两条件 LLM exact
两条件 fixed_decoder_exact
两条件 truncated
两条件 output_tokens
可用时的 finish_reason
两条件 raw_text_sha256
```

对于 invalid 或 truncated 回答，再加入足够诊断、但尽量短的 `raw_text` 开头和结尾摘录
（建议各不超过300字符），并归纳其失败形态，例如 token 上限、thinking 未闭合、空后缀、
Markdown 包裹、JSON 前后带解释或字段合同错误。摘录必须作为安全的 JSON escaped string
呈现；反引号、HTML 标记和控制字符也要转义，防止不可信模型输出破坏 Markdown。保留的
`raw_text_sha256` 始终对应未经转义的原文。安全呈现不是修改原回答，更不能改变 strict
parser 的正式分数。若摘录中意外出现凭证或私密路径，先遮蔽并注明发生了遮蔽。

如果 evidence 中有 low-level warning，报告 warning 计数及其是否集中于错误样本；不要为
得到好看的解释临时发明筛样规则。

## 5. 唯一需要交给用户的 Markdown 结构

服务器最终只交付 `J5B_CLOSEOUT_RETURN.zh.md`。文件必须自包含，并按以下顺序组织：

1. **执行摘要**：正式或重建结果、主差值、CI、最谨慎的机制判断。
2. **来源工件表**：第2节10个逻辑工件的 presence、相对路径、大小和 SHA-256。
3. **运行身份与偏差**：commit、模型与 generation binding、adapter 身份／改动、协议偏差。
4. **有效性与分母检查**：逐项 PASS／FAIL／UNKNOWN，并给证据；不能只写“全过”。
5. **正式主结果**：两个条件和 paired-root 主对比的精确值。
6. **端点与错误类别表**：第4.1节全部字段，计数必须闭合到每条件256。
7. **fixed-decoder×LLM 表**：第4.2节全部值和两条件差值。
8. **两张配对四格表与 root 差值分布**：第4.3节内容。
9. **全体失败形态与全部 discordant cases**：第4.4节聚合和逐行记录及必要安全短摘录。
10. **机制解释与结论边界**：证据支持什么、不支持什么、下一步建议。
11. **机器可读附录**：在同一个 Markdown 中加入一个 fenced `json` 代码块，至少包含：

```json
{
  "source_status": {},
  "run_identity": {},
  "validity_checks": {},
  "primary_contrast": {},
  "condition_metrics": {},
  "paired_sample_discordance": {},
  "fixed_decoder_paired_discordance": {},
  "root_delta_distribution": {},
  "mechanism_assessment": {
    "label": "unresolved",
    "evidence": [],
    "limitations": []
  }
}
```

上面只是字段合同，不是可直接复制的结果。必须用真实数据替换空对象。未知值写 `null` 并
说明原因，严禁猜测或捏造。

原 `report.json` 存在时，正式数字应从中程序化读取，避免手工抄写。原报告缺失时，所有
来自新评分目录的值都要显式标为 `reconstructed`。

## 6. 允许适配与不可改变项

服务器可以自主选择 Python／JSON 工具、CPU或GPU、依赖版本、容器、绝对路径、日志和
临时分析脚本。可以在本地生成中间文件，但用户最终只需要收到一个 Markdown。这里没有
单卡、clean Git、特定目录或性能门。

不得改变：

- 数据 split、seed、条件和配对；
- evidence、panel、responses、prompt、模型和 generation binding；
- strict parser、无效输出处理和固定分母；
- root-macro 主指标和 paired-root bootstrap；
- 原正式 report、scored records 和任何模型输出；
- 本轮“0次新增模型调用、0次训练”的边界。

## 7. 完成标准

以下条件全部满足，任务才算完成：

1. 服务器没有发起任何新模型调用或训练；
2. 8个上游工件均已定位；2个评分工件存在，或其缺失与重建状态已如实记录；
3. 所有条件、错误类别、四格表和分母闭合；
4. fixed decoder 已进入机制判断，且没有用未定义阈值作过强归因；
5. 原始工件和模型回答均未改写；
6. 唯一交付物是 `J5B_CLOSEOUT_RETURN.zh.md`，其中包含文本报告和机器可读 JSON 附录；
7. 文档明确声明：`0 new model calls`、`0 training`、原 formal artifacts 未改变；
8. 结论没有超出当前固定 SwitchDoor、双 `INTERACT`、冻结 predictor→probe→LLM 工作点；
9. 文档明确声明单 Markdown 手工交接不能替代原始工件的独立重评分。

服务器完成后，请只把这一份 Markdown 文件交给用户，由用户手动传回。
