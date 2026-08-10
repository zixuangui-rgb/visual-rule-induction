# SwitchDoor J6.5 实验包

本包比较 suite 公共 generation-only global-16 reference 与 `generation + field-level frozen-LLM semantic embedding` treatment，不在本包重复训练 control。

## 文件

- `EXPERIMENT_PROTOCOL.zh.md`：唯一人类可读科学协议；
- `config/experiment.json`：只保存 J6.5 方法变量；共同数据、模型、训练和评分事实只读 shared suite config；
- `CLAUDE.md`：服务器交接边界；
- `src/j65_semantic_alignment/`：core atom适配、固定span pooling、train-only field head 与loss；
- `tests/`：配置、atom泄漏、span、stop-gradient、loss平衡和共享control合同；
- `examples/`：仅供阅读的 core record 示例，不是正式 sidecar 输入。

共享数据、global-16、规则 SFT/评分与 registry 位于：

```text
experiments/_shared/switchdoor_j6_method_core_v1
```

## 本地无模型核查

```bash
python -m pip install -e ../_shared/switchdoor_j6_method_core_v1
python -m pip install -e '.[test]'
switchdoor-j65 validate-config
python -m pytest -q
```

正式训练由 shared suite runner 调用本包 plugin。core 冻结 prompt、数据顺序、family 权重、优化步骤、分母、checkpoint metadata 和训练绑定，本包只提供 projector/semantic-head/annotation hooks。服务器 backend 只实现张量前向、反向、保存和候选 token 分数，不能另定 schedule、loss 或 receipt。CUDA、GPU拓扑、路径和依赖不写死。

`config/runtime.example.json` 只是 shared runtime 的方法 overlay，不能单独运行；服务器必须先按其中的 `base_template` 为具体 seed 生成完整 attestation、两份初始化 receipt 和 paired stream。

```bash
switchdoor-j65 train \
  --suite-config ../_shared/switchdoor_j6_method_core_v1/config/suite.json \
  --runtime config/runtime.json \
  --data-dir /server/data --latent-dir /server/latents \
  --alignment-sources /server/alignment_sources.jsonl \
  --seed 2026081601 --output-dir /server/out/j65-seed1
```

另外两个注册seed使用相同命令。semantic atoms、证据帧和问题文本由 suite core 从 J6.2 的 roots、state targets 与注册历史确定性派生，不能人工补写。

confirmation 调用还必须同时传入 `--confirmation-authorization`、`--checkpoint-registry` 和 `--confirmation-registry`；缺任一项会由 shared core 拒绝。

## 运行顺序

```text
复用 common.global16_reference 三个seed
→ 训练 j65.semantic_embedding 三个配对seed
→ 冻结 treatment receipts
→ 等 suite 共21个 checkpoint 全部冻结
→ 一次性授权共同 confirmation
→ 进行 root 配对主对比
```

没有性能硬门。低分、塌缩或treatment变差都是要完整保存的结果。
