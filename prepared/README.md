# Prepared data placeholder

这个目录只保留说明文件。正式 Switch-Door 数据应在服务器上根据冻结的
`config/protocol.json` 和 release code 生成，不提交 Git。

开发机历史生成的 v1/v2 semantic 和 artifact hash 只保留在带版本边界的
历史审计文档中。它们不是当前 v3 的服务器 release，也不能作为复用 prepared
tree 的充分条件。服务器必须根据收到的精确 checkout 重新生成，或对自身
已存在的唯一候选 tree 做完整 scientific-input binding 和 prepared audit。

推荐形式：

```text
prepared/switchdoor-v2-<semantic_hash_prefix>/
├── locks/
├── public/
├── trainer_only/
├── scorer_only/
├── controls/
├── audits/
└── manifests/
```

`switchdoor-v2-*` 是当前实现沿用的 prepared data artifact
schema/dataset-ID 前缀，不是当前科学协议版本。唯一有效的当前协议是
`qwen35-9b-switchdoor-rgb-lora-thinking-ablation-v3`；不能因为 prepared
目录名含 `v2` 就复用历史 v2 release、prediction、attestation 或 checkpoint。

目录名是 `dataset_id`，由数据语义 hash 推导。它也不等于 formal
`release_signature`：formal signature 还要等模型/Processor interface、
LoRA target lock、Prompt/Schema、prepared manifests、environment/
compatibility evidence、adapter/helper 源码和 preparation-phase receipt
binding 全部就绪后，在 `FREEZE_RELEASE` 阶段形成。

权限边界：

- model runner 只能读取 `public`；
- LoRA trainer 只能额外读取 train/dev 的 `trainer_only`；
- scorer 才能读取 `scorer_only`；
- final labels 不能进入训练器、Prompt 或 checkpoint selector。

只有完成写入、通过 G0–G2 并原子发布的 prepared tree 才能进入后续 G3/G4。
只有 G0–G4 从底层 evidence 重算通过、模型锁齐全并形成 release signature
以后，才可进入正式 Stage A。临时生成目录不是正式 release。

不要在这里手工放答案、截图或不受 manifest 管理的文件。具体合同见
`../docs/02_ENVIRONMENT_AND_DATA_CONTRACTS.zh.md`。
