# Stage 2 服务器唯一结果回传合同

正式回传文件固定为 `STAGE2_SERVER_REPORT.md`，必须由
`switchdoor_stage2_action.report` 从一个 canonical object 渲染。正文和末尾唯一的
`canonical_result_json` fence 使用同一对象；禁止手改状态、指标或 claim。Raw artifacts 留在
服务器，通过本报告中的稳定路径、bytes 与 SHA-256 定位。

本模板与 renderer 都只要求 reference scorer 实际产生的统计量。报告文件自身不进入 artifact
index，因而不要求在文件内容中预写自引用 SHA-256。

Canonical decision/episode score 各自必须保留 `source_receipts`：一个 labels receipt 和非空
raw-row receipt 列表。Renderer 会重算这些文件的 SHA，先把每一行的 checkpoint、prompt、
implementation、latent/online-encoder 身份重新绑定到 registry 与 exposure，再用同一冻结 config
运行 `score_decisions/score_episodes` 并逐对象 exact compare；因此执行身份、aggregate、root
values、bootstrap CI、trace replay 或 source bytes 任一漂移都会拒绝生成正式报告。

## 1. Run identity、模型与冻结

Canonical `identity` 必须包含：

- protocol ID、run ID、source commit、config/protocol SHA-256；
- run start、run finish、report generated UTC，且时间单调；
- registry `build_implementation_identity` 的原始结构：prompt `{path, sha256}`、非空
  `implementation_files[{path, sha256}]` 与仅由这些内容摘要重算的 `aggregate_sha256`；服务器
  路径用于定位工件，不进入科学 identity；
- `model_bindings.encoder`：`status=PASS`、config 中完整 `expected`、loader 实际
  `observed/observed_sha256`，以及实际 latent-cache receipt 的 path/SHA；cache receipt 必须回指
  同一 encoder identity、decision latent manifest 和登记的 encoder checkpoint SHA；
- `model_bindings.language_model`：`status=PASS`、下方列出的 config 8-key `expected` 子集、实际
  `observed`，并固定以 `qwen_full × 第一个登记 seed` 为 reference；其 model-identity receipt
  必须就是该 cell 的正式 training receipt，包含相同 checkpoint SHA、正式训练 summary、模型
  revision 与 trainable scope；
- `model_bindings.frozen_parameter_audit`：expected/observed 都逐项确认 frozen base、embedding、
  lm head，trainable projector/rank-16 language LoRA，以及同 seed 配对初始化；不能只写总体 PASS；
- checkpoint registry path/current SHA、stable registry scientific SHA、checkpoint-grid SHA；
- freeze UTC、confirmation exposure receipt path/SHA、opened UTC 与 confirmation-data SHA。所有
  UTC 字段必须是带零时区偏移的 ISO-8601；renderer 会解析 registry/exposure 内容并重算 stable
  scientific/grid/exposure digests，而不只检查文件存在。

Decision 与 episode score 的 `execution_identity` 必须完全相同，并与上述 registry、exposure、
data、implementation identity 逐字段一致；confirmation 必须覆盖全部 21 checkpoint cells。
正文同时打印实际 runtime environment。环境版本、GPU 拓扑和 launcher 是记录项，不是固定
硬门；模型、代码和 freeze 身份是科学合同。常见 token/password/secret/proxy 字段会在
canonical object 与正文中递归脱敏，凭据本身不得成为回传内容。

`report_identity.json` 的完整模式如下。尖括号表示从已验证工件复制真实值，不是要原样保留
的字符串；尤其不要把整个 `config.language_model` 复制到 8-key `expected`：

```jsonc
{
  "protocol_id": "arc-agi3-stage02-oracle-rule-conditioned-action-v1",
  "run_id": "<run id>",
  "source_commit": "<source commit>",
  "config_sha256": "<sha256 of canonical config object>",
  "protocol_sha256": "<sha256 of EXPERIMENT_PROTOCOL.zh.md>",
  "run_started_at_utc": "<ISO-8601 UTC>",
  "run_finished_at_utc": "<ISO-8601 UTC>",
  "generated_at_utc": "<ISO-8601 UTC>",
  "implementation_identity": {
    "prompt": {"path": "<path>", "sha256": "<sha256>"},
    "implementation_files": [{"path": "<path>", "sha256": "<sha256>"}],
    "aggregate_sha256": "<registry implementation aggregate>"
  },
  "model_bindings": {
    "encoder": {
      "status": "PASS",
      "expected": "<copy exact config.encoder object>",
      "observed": "<copy exact latent receipt encoder_identity object>",
      "observed_sha256": "<sha256 of observed object>",
      "decision_latent_cache_receipt": {"path": "<final cache receipt>", "sha256": "<sha256>"}
    },
    "language_model": {
      "status": "PASS",
      "expected": {
        "model_id": "<config value>",
        "revision": "<config value>",
        "text_hidden_size": "<config integer>",
        "num_hidden_layers": "<config integer>",
        "base_weights_frozen": true,
        "token_embeddings_frozen": true,
        "lm_head_frozen": true,
        "thinking": false
      },
      "observed": "<copy exact qwen_full first-seed training receipt model_identity object>",
      "reference_recipe": "qwen_full",
      "reference_seed": "<first config training seed integer>",
      "model_identity_receipt": {"path": "<that training receipt>", "sha256": "<sha256>"}
    },
    "frozen_parameter_audit": {
      "status": "PASS",
      "expected": {
        "base_weights_frozen": true,
        "token_embeddings_frozen": true,
        "lm_head_frozen": true,
        "projector_trainable": true,
        "language_lora_trainable": true,
        "lora_rank": 16,
        "paired_qwen_initialization_verified": true
      },
      "observed": "<same exact 7-key object after audit>"
    }
  },
  "freeze_and_freshness": {
    "status": "PASS",
    "checkpoint_registry_receipt": {"path": "<registry path>", "sha256": "<current sha256>"},
    "registry_scientific_sha256": "<registry field>",
    "checkpoint_grid_sha256": "<registry field>",
    "frozen_at_utc": "<registry field>",
    "confirmation_exposure_receipt": {"path": "<exposure receipt>", "sha256": "<sha256>"},
    "confirmation_opened_at_utc": "<exposure/registry opened UTC>",
    "confirmation_data_sha256": "<exposure_sha256>"
  }
}
```

上面两个 `observed` 在真实 JSON 中必须是对象，不是说明字符串；它们分别直接来自 latent
receipt 与登记的 training receipt。`frozen_parameter_audit.observed` 也必须展开成与 expected
完全相同的 7-key 对象。这样保留单一事实源，避免手抄另一套模型身份。

## 2. Validity 与四 split 精确分母

`validity.checks` 必须恰好覆盖 `config/experiment.json` 的
`reporting.required_validity_check_ids`，不得用一个总体 PASS 替代。每行固定字段为：

| check_id | expected | observed | status | evidence `{path, sha256}` | consequence |
|---|---|---|---|---|---|

`status` 只能是 `PASS/FAIL/UNKNOWN`。Evidence 必须指向服务器上的审核工件。

`validity.split_denominators` 必须恰有 preflight、train、dev、confirmation 四行；每行的
expected 与 observed 均包含 roots、decisions、episodes。Expected 只能由 config 的
`roots × decisions_per_root/scenarios_per_root` 产生，renderer 会精确核验：

| split | roots | decisions | episodes |
|---|---:|---:|---:|
| preflight | 64 | 1024 | 256 |
| train | 2048 | 32768 | 8192 |
| dev | 256 | 4096 | 1024 |
| confirmation | 512 | 8192 | 2048 |

任一 check 或分母非 PASS，或存在非 `NONE` protocol deviation，自动状态优先为
`CONTRACT_INVALID`。报告仍展示已观测 scores，但不得产生 supported claim。

若注册的数据、身份或基础设施停止条件在完整评分前已触发，则使用同一 renderer 的
`EARLY_INVALID` 模式：`validity.early_stop` 只需记录停止阶段、config 中的注册原因、事实说明
与未完成工作；decision/episode score 均为空或显式 `NOT_AVAILABLE`。此时仍须列出全部注册
validity checks 与四 split 的 expected/observed 分母，自动状态只能是 `CONTRACT_INVALID`，
supported claim 为空。未运行项固定标为 `NOT_MODEL_EVIDENCE`，不能解释成模型阴性结果。

Early-invalid 仍保留基础 run identity。尚未产生的 `implementation_identity` 必须为
`{"status":"NOT_AVAILABLE|INVALID","reason":"..."}`；`model_bindings` 与
`freeze_and_freshness` 也使用同一 `status + reason` 形式。已经存在的对象则填写其真实结构，
不得为通过 renderer 而伪造一次 freeze 或模型加载。

## 3. 21-cell checkpoint grid

`checkpoint_completion` 必须是 7 recipes × 3 seeds 的精确笛卡尔积，不得只列成功项或最佳
seed。每行必须包含：

| 字段 | 含义 |
|---|---|
| recipe / seed / family | 注册 cell 身份 |
| initial_trainable_state_sha256 | trainable 初始化 receipt；同 seed 六个 Qwen arms 必须相同 |
| train_roots / train_records | 2048 roots；一般为 32768 records，C3 composition 为 26624 |
| final_epoch | 固定为 3 |
| checkpoint_path / checkpoint_sha256 | 服务器 checkpoint 绑定 |
| training_receipt_path / training_receipt_sha256 | 训练 receipt 绑定 |
| train_status / dev_status | 完整运行状态，正式完成均为 PASS |
| confirmation_decisions | 每 cell 固定 8192 |
| confirmation_episodes | qwen_full 每 seed 为 4096；其他 arms 为 0/未注册 |

低分或模型级失败保留在固定分母中，不改变 checkpoint cell 是否完成的含义。
完整报告生成时，21 个 trainable-only checkpoint 与 21 份 training receipt 必须仍存在，renderer
会重算全部实际 SHA，并核对正式训练分母、模型身份和 frozen input identity；作为最终模型绑定的
reference `qwen_full` checkpoint 还会重新读取内部 header、projector/LoRA sections、tensor schema
和 trainable scope。冻结 Qwen base 本体不打包进这些 checkpoint，也不在报告阶段重复 hash。

唯一例外是上述 `EARLY_INVALID`：只列停止前确实完成的、无重复的 checkpoint 子集（可以为
空），同时在 early-stop 记录中列出缺失工作；`dev_status` 可据实为 `PASS/FAIL/NOT_RUN`，
confirmation 数量只能是该 cell 已完整产生的注册分母或 0。不得为未运行 cell 伪造 FAIL 行，
也不得把部分输出冒充一个完整 cell。

## 4. Primary、直接面板与控制

正文直接呈现 scorer 的真实字段：

- `primary.qwen_full`、`primary.qwen_rule_blind`；
- `primary.qwen_full_minus_qwen_rule_blind` 的 estimate、95% root-first CI、roots、bootstrap
  replicates 与 seed；
- 每 recipe 的 optimal-action probability mass、missing/invalid 与五动作 confusion；
- 每 recipe × panel 的 root-macro pair joint exact、per-seed point、non-flip 和
  `root_distribution`；
- 五个 `recipe_contrasts` 与 `specificity_contrast`。

Raw `root_values` 和逐预测 rows 不嵌入 Markdown；它们由 artifact index 中的 root aggregates、
bootstrap payload 和 decision rows 提供。

C3 composition 单独显示为 `DIAGNOSTIC / non-blocking`。它必须报告，但不进入自动状态，不能
阻断 qualification。

## 5. Natural response episodes

按 correct rule 和 paired response-flipped rule 分别显示 scorer 实际产生的：success rate、
mean capped action cost、capped failure rate、root-macro action regret、missing/invalid、per-seed
结果、failure counts 与 root distribution。另显示 paired regret contrast 和 trace receipt。

Paired contrast 的正方向固定为：`flipped-rule regret - correct-rule regret > 0`。Episode trace
receipt 必须表明 gold environment rule 已由 scorer 用注册 physics 独立重放核验。

## 6. Automatic adjudication

Operator 不提供 `result_state`。Renderer 从 config 读取每个 criterion 的 score source、CI
方向与有序 state priority，保存：

| criterion_id | role | estimate | ci95 | status | source | decision_rule |
|---|---|---:|---|---|---|---|

统一规则为：CI lower `> 0` 时 PASS；CI upper `<= 0` 时 FAIL；否则 INDETERMINATE。Qualifying
criteria 是 primary mapping、response、history、visual、correct-rule alignment（不是组合语义）、neutral specificity 与
natural rollout；compact 是诊断性分流项；composition 不在 trace 中。

`matched_priority_index`、`final_result_state` 与 `overall_status` 完全自动产生。不得根据
operator prose、单 seed、composition 或未注册指标覆盖。

## 7. Runtime ledgers 与 artifact index

Engineering adaptations、protocol deviations、incidents 必须分开，各至少一行；确实没有时用
相应 ID 为 `NONE` 的显式记录。环境适配不自动构成 deviation。

Artifact index 至少覆盖 config 中的 `required_artifact_roles`：data receipt/audit、latent receipt、
checkpoint registry、decision rows、episode traces、root aggregates、bootstrap payload、runtime
metadata 和 canonical score payload。每行固定包含：

| logical_role | present | path | bytes | sha256 | producer | verification_status | note |
|---|---|---|---:|---|---|---|---|

正式行必须 `present=true`、`verification_status=PASS`，路径由服务器可解析。不得包含凭证。
Renderer 会实际读取每一行的文件并重算 bytes/SHA，不能只信 index metadata。`EARLY_INVALID`
只要求索引停止时已经存在的工件，不要求伪造尚未产生的 registered roles；所列每个文件仍
必须通过相同的逐文件核验。

完整报告中三项不是自由索引：`checkpoint_registry` 必须与 freeze identity 的 registry receipt
完全同 path/SHA，`latent_receipt` 必须与 encoder model binding 的 final decision-cache receipt
完全同 path/SHA，`canonical_score_payload` 必须与 `report --score` 实际消费文件完全同
path/SHA。其余抽象聚合角色继续由实际 producer 据实登记。

## 8. Claim boundary 与 operator prose

Supported claims 由自动状态生成，不接受输入文件或命令行自由文本：

- 仅 `QUALIFIED_STAGE2_DIRECT_RULE_ACTION` 引用 `scope.highest_claim`；
- 其他所有状态的 `supported` 均为空；
- `not_supported` 来自 config 的明确排除项。

一句结论与下一步保存在 `operator_prose`，每项 role 固定为
`operator_prose_not_used_for_adjudication`。它们用于解释和交接，不能改变状态或 claims。

## 9. 唯一 canonical JSON

报告末尾只能有一个 `canonical_result_json` fence。其顶层 schema 与正文完全一致：

- `schema_version`
- `execution_mode`（`COMPLETE` 或 `EARLY_INVALID`）
- `identity`、`environment`、`model_bindings`、`freeze_and_freshness`
- `validity`
- `checkpoint_completion`
- `results`
- `adjudication`
- `ledgers`
- `artifact_index`
- `claim_boundary`
- `operator_prose`

JSON 使用 UTF-8、sorted keys 和有限数值。不要在正文或机器块外附第二份 summary、第二套
状态或手算指标。
