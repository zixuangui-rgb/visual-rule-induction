# 给服务器 Claude Code 的 J5A 交接说明

## 任务

完成一项 fresh、paired、inference-only 的规则到行为接口验证。J4C 已按事前点估计规则选择
`structured_observed_support`：227/256，高于 predicted 的 211/256；该差异的区间跨零，不要
改写为统计显著优势。

J5A 在 64 个全新 roots 上让同一冻结 Qwen3.5-9B 分别从 observed evidence 和 direct RGB 推断
两字段规则。每份模型规则只生成一次、不做人工修复，并交给同一固定 BFS；规划器使用精确符号
任务状态，环境按 gold hidden rule 转移。主 committed full-rule gold-optimal success 按构造与
规则 exact 等价，所以本实验检查 fresh 泛化、接口接合和错误传播，不是 learned planning 或完整
视觉闭环。

先阅读：

1. `config/experiment.json`：唯一机器可读科学事实源；
2. `EXPERIMENT_PROTOCOL.zh.md`：设计、统计和结论边界；
3. `INTERFACE_CONTRACTS.zh.md`：evidence/response 精确合同；
4. `README.zh.md`：最短执行流程。

## 首要工作

三个冻结 probe heads 已作为 base64 文本随包提供。先解码并核对它们：

```bash
python3 -m j5_rule_to_action materialize-probes \
  --output-dir artifacts/probe_heads
```

不要自行重训或替换它们。当前 config 已记录 observed 选路和两项汇总计数，但没有伪造服务器
J4C 报告 hash。再把真实 J4C `report.json` 交给：

```bash
python3 -m j5_rule_to_action freeze-j4c-selection \
  --report /path/to/real_j4c_report.json
```

成功后 status 才会变为 `frozen_for_formal_run`。不要手改 hash 或绕过这一步。大体积的 V-JEPA
source 和 encoder checkpoint 仍由服务器准备。实际路径、device、cache 属于工程适配；source
commit、checkpoint hash 和 probe hash 属于
科学身份，reference observer 会现场核验。

按 README 对 J4C 全部 256 个唯一公开 sample 做 exact parity，并用 `--output` 写出机器回执。
命令还会核对 J4C 自带的 `data/source_receipt.json`，并在回执中绑定该文件及 public aligned
samples 的 SHA-256。带 `--limit` 的结果只是 smoke，不能用于 confirmation。development evidence 不需回执或 J4C
数据包；confirmation exporter 必须同时用 `--parity-receipt` 和 `--j4c-package` 传入完整回执及其
对应的 J4C 公共数据包，并现场重算 `aligned_samples.jsonl` 的 SHA-256。这是来源/接口有效性检查，
不是低分就停的性能门；回执是可复核的来源记录，不应被夸大为抵御恶意篡改的密码学证明。
然后生成 development evidence、联调真实后端，最后保持科学项不变运行 confirmation。

## 不可静默改变的科学项

- observed 选路、J4C receipt、observed encoder/probe/preprocessing spec；
- 完整 256-sample J4C parity 机器回执，以及 confirmation exporter 对回执和当前 J4C 公共
  `source_receipt.json`、`aligned_samples.jsonl` 身份的强制校验；
- Q0 只提供 answer-neutral hash 排序，不把 Q0 像素送入 observed encoder；
- Qwen3.5-9B revision、无 adapter、thinking 与完整 generation profile；
- 8-root development / 64-root confirmation、种子、新鲜性与 C0–C3 配对结构；
- observed/direct 的冻结 prompt、输出合同、单 completion、无内容重试和固定分母；
- 每题一份模型规则原样复用于 mapping/response 两任务；
- 精确符号 task state、固定 BFS、gold-rule environment、committed 主执行；
- oracle/field-flip 数据有效性检查、root-cluster bootstrap 和主指标；
- confirmation 不参与 prompt、checkpoint、选路或工程参数选择；
- 非法/空白/截断答案计错，不能语义修复或回退 gold；
- `performance_gate=null`：低分、无提升、恒猜或 CI 跨零不得让实验提前停止。

如果必须改变以上内容，请记录为协议偏差或新实验，不要仍称 J5A v1。

## 可以自主适配的工程项

- Python/torch/transformers 等兼容依赖；
- GPU 数量、拓扑、batch、并行、sharding、attention backend 和启动器；
- checkpoint/cache/输出绝对路径、容器、scheduler 和日志；
- vLLM、Transformers、SGLang 或其他后端；
- 不改变 public request、response identity、模型状态和生成语义的 transport/adapter 实现。

`config/runtime.example.json` 不是硬件方案。你可以不用参考 runner，直接产生满足合同的完整
`responses.jsonl` 和 `run_meta.json`。不要为了符合本包而降低服务器实际可用并行能力。

## 推荐顺序与交付

```text
tests + data audit
  -> materialize and hash-check bundled probes
  -> bind real J4C report
  -> full 256-sample public J4C observed parity receipt
  -> development evidence/panel/real-backend smoke
  -> confirmation evidence exported only after validating the parity receipt
     against the same J4C public aligned-samples file
  -> confirmation panel
  -> complete 512-request inference
  -> fixed-denominator score
```

development 只能修图片加载、batch/transport、输出提取与运行记录，不能据答案调科学项。正式交付
至少保留：冻结后的 config、完整 parity 机器回执、evidence、panel manifest/public requests、完整 responses、
run metadata、score report，以及简短环境/协议偏差说明。

不要把 mock、oracle、单元测试或本地 parity 写成真实模型结果；不要把 J5A 写成 JEPA 对 RGB 的
encoder-only 因果实验、LLM 自主规划或 ARC-AGI-3 结果。
