# Stage 4 有限回传 Result Capsule 合同

状态：**这是正式 scorer 的实际输出合同，不是实验结果。** 不得手填 estimate、CI、support 或结论。

服务器原始数据不能回传。正式 `score` 只导出一个不含样本级信息的 canonical
`stage4_result_capsule.json`，CLI 另行给出该文件的 SHA-256。Capsule 数值直接来自同一 artifact root 下
绑定的 freeze receipt、confirmation execution receipt 与 `confirmation_raw.jsonl`。

## 所有 capsule 都有的公共 envelope

- `schema`、`protocol_id`、`scientific_config_sha256`；
- `evidence_scope`：raw 留服务器、服务器是否完成正式 evaluation 与登记 binding checks、接收端未做独立
  raw replay；正式回传时 `fixture_mode` 必须为 `false`；
- `identity`：冻结 V-JEPA checkpoint SHA、freeze SHA、可选 source revision、runtime-record SHA、去路径化的
  checkpoint/code registries，以及 confirmation execution receipt SHA；
- `execution`：四类 raw records、independent roots、transition rows、base/learned decision cells、6 predictor
  与 3 Value jobs 的 expected/observed 分母，以及按 record type 聚合的 model-output failures；
- `validity`：`execution_contract_valid`、scientific deviations 和结构化 invalid reasons；
- `artifact_receipts`：只含 `logical_name`、bytes、SHA-256、producer、verification status，不含服务器路径；
- `claim_boundary` 与 `result_state`。

Scorer 会核对：freeze 与当前 artifact root；全部 prerequisite/code/checkpoint registries；confirmation
dataset/latent receipts；execution receipt 与 raw SHA；登记的 128 roots、3 seeds、2 arms、red/blue × mapping
× visual 的 8-cell roster；30 rule pairs/root；4 state pairs/root；1-NN reference roster；以及每个有效 decision
的五个 predictor receipts。Unexpected type、重复/缺失 key、domain 错误或 exact-reference 不一致均 fail closed。
Dataset binding 还要求预登记 root-manifest/transition-semantic SHA 与逐 PNG decoded-RGB SHA 一致。

## 有效执行分支

`execution_contract_valid=true` 时还必须包含：

- `primary`：两臂 root-mean 8-cell first-action accuracy、配对差、two-sided 95% root bootstrap CI 与登记的
  bootstrap contract；
- `mandatory_support`：decoder-free rule assignment、strict 8-cell joint、绝对 successor nRMSE（full 对
  blind/copy-current 的 root-first CI）、informative/neutral selectivity、five-action successor-class
  assignment、open/closed state donor assignment 与 real-next Value ceiling；
- `references`：copy-current、input-matched 1-NN、real-next ceiling、exact robust-potential reference，并明确
  标为 untrained；
- `promotion`：每条配置阈值的 observed/comparator/threshold/pass、总 decision，以及这些规则不是 validity
  gates 的标记。

Strict 8-cell joint 是 mandatory report，但配置没有为它临时设 promotion threshold。只有 rule-pair
predictor output failure 才会令 full/blind/copy 的绝对 nRMSE 固定分母不可计算；decision 的 Value failure
不污染该 predictor estimand。1-NN nRMSE 有独立状态，1-NN Value score failure 只把自己的 nRMSE 置
`null`。相应 promotion rule 在输入不可计算时自动不通过；失败行仍在动作分母中计错，执行本身仍可有效。

## 无效执行分支

任一 binding/schema/roster/deviation 失败时，scorer 生成：

- `execution_contract_valid=false`；
- `result_state="INVALID_EXECUTION_CONTRACT"`；
- 公共 envelope 和 `validity.invalid_reasons`；
- 不填 `primary`、`mandatory_support`、`references` 或 `promotion`，避免把不可解释数字包装成结果。

基础设施未完成不是 capsule result state。缺工件、OOM、scheduler/文件系统中断时不要运行正式 score，也
不要生成伪 capsule；只转达明确标为“非实验结果”的结构化 execution status。完全相同 binding 下可恢复
缺失工作，不能选择性重跑低分 cell。

## 禁止包含

- root/row/pair/context/frame IDs，逐 root/seed/cell 数值或 bootstrap draws；
- RGB、latent、WorldSpec/WorldState、逐候选 prediction/Value score/planner trace；
- checkpoint bytes、raw model output、训练 batch 或 logs；
- hostname、用户目录、服务器路径、凭据、环境变量、stack trace 或依赖全树；
- 未预注册 subgroup、人工挑选 seed/cell、自由改写 claim；
- 省略 CI、固定分母、mandatory support、model failures 或 validity 的有利摘要。

## 生成、转达与解读

- JSON 使用 sorted-key、UTF-8、无多余空格、有限 number、末尾单换行；不可用量使用结构化状态/`null`，
  不用 NaN/Inf；
- scorer 拒绝覆盖已有 capsule；正式文件名固定为 `stage4_result_capsule.json`；
- 同时转达完整 capsule 与 CLI 报告的 SHA-256；SHA 只防错传/错配，不是第三方审计证明；
- 接收端先确认 `fixture_mode=false`、SHA、protocol/config/freeze/execution identities、validity 和全部分母，
  再读取 primary/support/promotion；
- 只有 `QUALIFIED_ORACLE_RULE_JEPA_BRIDGE` 才允许引用配置中的最高声明。其他有效状态只能引用其登记诊断
  含义；无 raw bytes 时，接收端不能声称本地独立复现或产生 capsule 字段之外的新分析。

服务器内部完成的是一次正式 evaluation、登记 receipt/roster 检查和聚合，不是第二套独立模型重放。若需
新的样本级分析，应在服务器上建立新的事前协议版本，不能从 capsule 猜测。
