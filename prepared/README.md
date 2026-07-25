# Prepared data placeholder

这个目录只保留说明文件。正式 Switch-Door 数据应在服务器上根据冻结的
`config/protocol.json` 和 release code 生成，不提交 Git。

开发机曾用当前代码快照做过两次正式规模的临时生成验收，两次 semantic
SHA-256 都是
`4e27cb05c8cd9e0b6f04e848b480c015d28686912fdd99fa73045c544e0eacbf`，
artifact manifest SHA-256 都是
`9f00f2da9f382c569bf4994fd8fd20edbc42beede6fb85b757a0d46f2795ae64`。
这些临时目录没有放入本包，也不是服务器 release；服务器必须重新生成或对
自身已存在的唯一候选 tree 做全量审计，不能只对照这两个 hash 就跳过步骤。

推荐形式：

```text
prepared/switchdoor-v1-<semantic_hash_prefix>/
├── locks/
├── public/
├── trainer_only/
├── scorer_only/
├── controls/
├── audits/
└── manifests/
```

目录名是 `dataset_id`，由数据语义 hash 推导。它不等于 formal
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
