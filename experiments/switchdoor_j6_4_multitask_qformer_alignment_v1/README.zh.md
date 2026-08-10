# SwitchDoor J6.4 实验包

本包只实现一个单因素比较：共享的 generation-only global-16 reference 与 `generation + ITC + ITM` treatment；不重训第二份 control。

## 文件

- `EXPERIMENT_PROTOCOL.zh.md`：人类可读科学协议；
- `config/experiment.json`：只保存 J6.4 方法变量；共同数据、模型、训练和评分事实只读 shared suite config；
- `CLAUDE.md`：服务器 Agent 的不可改项、可适配项和交付物；
- `src/j64_multitask_alignment/`：core-record 适配、multi-positive ITC、ITM 和薄后端接口；
- `tests/`：配置、负例、loss、head 隔离和共享 control 合同；
- `examples/`：仅供阅读的 core record 示例，不是正式 sidecar 输入。

共享 global-16、数据读取、历史对齐、规则 loss/评分、root bootstrap 与21-checkpoint registry 位于：

```text
experiments/_shared/switchdoor_j6_method_core_v1
```

## 本地无模型核查

```bash
python -m pip install -e ../_shared/switchdoor_j6_method_core_v1
python -m pip install -e '.[test]'
switchdoor-j64 validate-config
python -m pytest -q
```

正式训练通过 shared suite runner 调用本包 plugin；core 冻结 prompt、数据顺序、family 权重、优化步骤、分母、checkpoint metadata 和训练绑定，本包只提供 projector/objective/annotation hooks。服务器 backend 只实现张量前向、反向、保存和候选 token 分数，不能另定 schedule、loss 或 receipt。GPU、CUDA、路径和并行方案不写死。

`config/runtime.example.json` 只是 shared runtime 的方法 overlay，不能单独运行；服务器必须先按其中的 `base_template` 为具体 seed 生成完整 attestation、两份初始化 receipt 和 paired stream。

```bash
switchdoor-j64 train \
  --suite-config ../_shared/switchdoor_j6_method_core_v1/config/suite.json \
  --runtime config/runtime.json \
  --data-dir /server/data --latent-dir /server/latents \
  --alignment-sources /server/alignment_sources.jsonl \
  --seed 2026081601 --output-dir /server/out/j64-seed1
```

另外两个注册seed使用相同命令。observable annotations、问题文本与单事实候选由 suite core 从 J6.2 的 roots、state targets 和注册历史确定性派生，不能人工补写。

confirmation 调用还必须同时传入 `--confirmation-authorization`、`--checkpoint-registry` 和 `--confirmation-registry`；缺任一项会由 shared core 拒绝。

## 运行顺序

```text
复用 common.global16_reference 三个 seed
→ 训练 j64.multitask_qformer 三个配对 seed
→ 冻结 treatment receipts
→ 等 J6.4–J6.8 共21个 checkpoint 全部冻结
→ 一次性授权共同 confirmation
→ 进行 root 配对主对比
```

不存在性能硬门。只有泄漏、错配、非法 hard negative、冻结模型被更新、缺样本或非有限计算等会使实验无效。
