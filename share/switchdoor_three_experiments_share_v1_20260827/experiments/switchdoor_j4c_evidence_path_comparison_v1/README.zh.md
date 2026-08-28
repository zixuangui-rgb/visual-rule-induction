# SwitchDoor J4C：证据接口配对诊断

J4C 比较同一个裸多模态模型从四种完整证据接口恢复两字段隐藏规则的能力：

1. 直接读取 H0/H1/H2/Q0 四张 RGB；
2. 读取 V-JEPA observed latent 经冻结 probe 解码的状态；
3. 读取 action-conditioned predictive latent 经冻结 probe 解码的状态；
4. 读取特权 oracle 状态。

唯一主比较是 `structured_predicted_query - direct_rgb_public_input`。这测的是完整接口
效用，不是“纯 JEPA encoder 是否优于 RGB”。

## 当前冻结范围

- 数据：J4A 已使用的 64 roots、256 题；它们只构成 post-result 配对诊断，不是新的
  confirmation；
- 请求：每题四路，共 1024 次；root 才是统计独立单位；
- 模型：与 J4A/J4B 相同的裸 Qwen3.5-9B 固定 revision，无 adapter、无新训练；
- 生成：thinking-on，四路共享同一 8192-token combined cap 和配对 seed；
- 旧响应：不复用 J4A 的高截断 completion，四路全部重跑；
- 评分：全分母 root-macro full-rule exact；截断、空白和非法 JSON 均计错；
- 门控：没有性能阈值，完整面板无论高低都报告。

精确定义只在 `config/experiment.json` 维护；完整解释边界见
`EXPERIMENT_PROTOCOL.zh.md`。

## 最短运行流程

从本目录执行：

```bash
PYTHONPATH=src python3 -m j4c_evidence_paths validate-config
PYTHONPATH=src python3 -m j4c_evidence_paths audit-bundle
PYTHONPATH=src python3 -m unittest discover -s tests -v

PYTHONPATH=src python3 -m j4c_evidence_paths build-panel \
  --output-dir artifacts/panel
PYTHONPATH=src python3 -m j4c_evidence_paths audit-panel \
  --panel-dir artifacts/panel
```

服务器 Agent 可采用两种执行方式：

- 直接适配 `artifacts/panel/public/requests.jsonl` 到现有推理后端；
- 使用本包的顺序 HF 参考实现：

```bash
cp config/runtime.example.json artifacts/runtime.json
# 按服务器现实填写 backend_id 和加载参数，不改变模型身份或生成合同。

PYTHONPATH=src python3 -m j4c_evidence_paths run-hf \
  --panel-dir artifacts/panel \
  --runtime artifacts/runtime.json \
  --responses artifacts/responses.jsonl \
  --run-meta artifacts/run_meta.json
```

HF 参考实现不规定 GPU 数、并行方式或调度器。服务器可以改用 vLLM、SGLang、分片或
其他兼容实现，只要生成相同响应合同和运行 metadata。

本包按源码目录运行，不承诺把数据、图片和 prompts 打进 wheel；不要把 `pip install .`
当作正式入口。`input_tokens` 与 `latency_seconds` 是描述性成本字段，后端确实无法提供时
写 `null` 并记录原因，不影响主准确率评分；图片数和输出 token 数仍必须提供。

全部响应完成后评分：

```bash
PYTHONPATH=src python3 -m j4c_evidence_paths score \
  --panel-dir artifacts/panel \
  --responses artifacts/responses.jsonl \
  --run-meta artifacts/run_meta.json \
  --output artifacts/report.json
```

## 文件结构

```text
config/experiment.json          唯一机器可读科学合同
config/runtime.example.json     环境适配示例
data/public/                    四路 catalog 与 RGB 资产
data/scorer_only/labels.jsonl   仅评分使用的答案
prompts/                        冻结模型可见说明
src/j4c_evidence_paths/panel.py 请求与私有索引
src/j4c_evidence_paths/inference.py  可替换 HF 参考后端
src/j4c_evidence_paths/scoring.py    严格连接、评分与报告
tests/test_core.py              科学合同、泄漏和评分测试
```

`aligned_samples.jsonl` 整行不是模型输入。panel builder 每次只抽取一条 path，并把
公开 request 与 `sample/root/path` 私有索引分开。模型只能收到 request 中的
`model_input`；图片路径和哈希只用于加载二进制资产，不能转成提示词文字。

## 服务器可以改什么

可以调整依赖版本、GPU 拓扑、并行、batch、缓存、容器、绝对路径和后端实现。不可改变
四路配对、模型状态、生成配置、模型可见内容、固定分母、严格 JSON、主比较和无性能门
原则。基础设施失败需要补齐原请求；已经得到的低分、截断或非法答案不能按内容重试。
