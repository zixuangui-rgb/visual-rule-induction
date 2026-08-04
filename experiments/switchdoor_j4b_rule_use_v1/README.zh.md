# SwitchDoor J4B：显式规则是否真正控制 LLM 的下一状态预测

这个独立实验包只回答一个问题：给定 J4A 相同的裸模型一条明确的
SwitchDoor DSL 规则后，它对同一状态和 `INTERACT` 动作的预测是否会按照规则
发生改变。

它不再测试视觉、JEPA evidence 读取或规则归纳，也不训练 LoRA。J4A 的固定
executor 已经证明 DSL artifact 可以执行；J4B 新测的是 **LLM 自己能否使用这条
显式规则**。

## 当前准备状态

- 科学协议、冻结 source subset、面板生成器、严格 scorer 和参考 HF runner 已提供；
- source subset 固定包含 16 个 root、每个 root 的 C0–C3 四条规则以及两类可区分
  probe；
- 640 行是 20 种规范语义输入在不同 source sample 与配对 seed 下的重复测量，不把
  它们宣称为 640 种独立题型；
- `predicted_rule` 条件必须等 J4A 正式结果产生后，由 J4A 的
  `records.jsonl + report.json` 构造，包内没有伪造模型结果；
- 没有性能硬门，低分、恒定输出或忽略规则都应完成并报告。

## 文件结构

```text
config/experiment.json          唯一机器可读科学事实源
config/runtime.example.json     参考 runner 的环境示例
data/source/                    从 J4A 数据中事前哈希选择的冻结子集
prompts/apply_rule.txt          模型任务说明与 DSL 公共语义
src/j4b_rule_use/               数据审计、面板、推理、评分
tests/test_core.py              核心科学合同测试
examples/                       一组可人工核对的模型输入输出
EXPERIMENT_PROTOCOL.zh.md       完整科学协议
CLAUDE.md                       服务器 Agent 交接边界
```

## 最短执行流程

以下命令从本目录运行。服务器可以使用 editable install，也可以直接设置
`PYTHONPATH=src`。

```bash
PYTHONPATH=src python -m j4b_rule_use validate-config
PYTHONPATH=src python -m j4b_rule_use audit-source
PYTHONPATH=src python -m unittest discover -s tests -v
```

J4A 评分完成后构造固定 640-request panel：

```bash
PYTHONPATH=src python -m j4b_rule_use build-panel \
  --j4a-records /path/to/j4a/results/records.jsonl \
  --j4a-report /path/to/j4a/results/report.json \
  --output-dir artifacts/panel
```

包内提供的是可替换的顺序 HF 参考 runner：

```bash
cp config/runtime.example.json artifacts/runtime.json
PYTHONPATH=src python -m j4b_rule_use run-hf \
  --panel-dir artifacts/panel \
  --output artifacts/responses.jsonl \
  --runtime artifacts/runtime.json
```

服务器 Agent 可以改用 HF、vLLM、SGLang、服务 API、单卡或多卡。它只需要保持
协议中的模型状态、messages、统一 generation profile、单次 completion 和固定请求
身份，并生成兼容的 responses 与 run metadata。不要把整行 request envelope 发给
模型；模型只能收到每行的 `messages`。

评分：

```bash
PYTHONPATH=src python -m j4b_rule_use score \
  --panel-dir artifacts/panel \
  --responses artifacts/responses.jsonl \
  --output-dir artifacts/results
```

参考 runner 自动写出 `responses.meta.json`。自定义 backend 也应提供同等语义的
run metadata；路径不同可用 `--response-meta` 指定。

## 无模型 smoke test

下面只验证代码管线，生成结果明确标记为 mock，不能作为模型证据：

```bash
PYTHONPATH=src python -m j4b_rule_use mock-responses \
  --panel-dir artifacts/panel \
  --output artifacts/mock_supplied.jsonl \
  --mode supplied

PYTHONPATH=src python -m j4b_rule_use score \
  --panel-dir artifacts/panel \
  --responses artifacts/mock_supplied.jsonl \
  --output-dir artifacts/mock_results \
  --allow-mock
```

正式 scorer 默认拒绝 mock。

## 自定义 backend 最小输出

每个固定 request 恰好一行：

```json
{
  "schema_version": 1,
  "request_id": "j4b_opaque_id",
  "messages_sha256": "copied_from_request",
  "request_seed": 123,
  "raw_text": "<full decoded completion>",
  "answer_text": "{\"red\":\"open\",\"blue\":\"closed\"}",
  "runtime_error": null,
  "truncated": false,
  "mock": false
}
```

基础设施错误可以补同一个 request；模型已经返回的非法、空白或截断答案不得按内容
重试，并始终保留在分母中。若同时提供 `raw_text` 与 `answer_text`，后者必须严格等于
协议规定的 thinking 后缀提取结果；不得把清洗或修复后的答案写入 `answer_text`。
