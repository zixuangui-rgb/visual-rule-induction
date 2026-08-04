# SwitchDoor J4A：裸 Qwen3.5-9B 读取 JEPA-derived 结构化证据

## 这一步做什么

前面的 J0.5–J3 已经把 RGB 历史变成了无答案的低层动态读数：物体位置、agent 所在
位置，以及两次 `INTERACT` 前、中、后的门状态。这个包不再训练任何东西，只把这些
读数交给固定的裸 `Qwen/Qwen3.5-9B`，看它能否输出：

```json
{"switch_mapping":"same_color","door_response":"toggle"}
```

主问题是：LLM 能否读懂 `predicted_query` 证据。`oracle_query`、
`observed_support` 与 `h2_only` 只作配对的接口定位诊断。由于这些通道的观测角色和记录
数并不完全相同，它们之间的差值不是严格的因果误差分解。

本包没有 direct-RGB 条件，因为 RGB 裸测/LoRA 已由相邻的 confirmation 实验单独完成。
这里强行重复 RGB 会把“接口是否能读懂”混成不公平的 JEPA-vs-RGB 系统比较。真正的
同题、预算匹配比较留到 J4C。

## 文件结构

```text
config/experiment.json        唯一机器可读科学合同
data/public/tasks.jsonl       模型输入来源，不含答案
data/scorer_only/             标签和八个反事实执行 probe
data/subset_receipt.json      上游来源及固定 root 子集
prompts/infer_rule.txt        唯一任务 prompt
src/j4a_evidence/             数据审计、请求、参考 backend、严格 scorer
tests/                        无模型合同与端到端 fake-response 测试
```

旧的大型结构化证据包中的 DSL、executor、匿名化、compatibility solver、root 计分和
Qwen backend 思想被保留；LoRA、recipe 搜索、三 seed、consequence LLM、final 解盲、
release bundle 和递归审计链均未带入。

## 推荐运行顺序

在本目录中建立服务器自己的 Python 环境，然后：

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python -m j4a_evidence validate-config
python -m j4a_evidence audit-data
python -m j4a_evidence build-requests --output-dir artifacts/requests
```

`run-hf` 参考实现还需要服务器提供与 Qwen3.5 兼容的 PyTorch/Transformers；若改用
vLLM、SGLang 或其他服务 backend，则由服务器 Agent 适配相应依赖。

复制并如实修改 runtime。模型、revision、BF16 和无权重量化固定；服务器可适配设备、
并行、kernel 与 backend：

```bash
cp config/runtime.example.json runtime.json
```

参考 Hugging Face runner 可以这样运行两个 panel：

```bash
python -m j4a_evidence run-hf \
  --requests artifacts/requests/thinking_on.jsonl \
  --output artifacts/responses/thinking_on.jsonl \
  --runtime runtime.json

python -m j4a_evidence run-hf \
  --requests artifacts/requests/thinking_off.jsonl \
  --output artifacts/responses/thinking_off.jsonl \
  --runtime runtime.json
```

服务器 Agent 可以改成 batching、多卡或推理服务，只要保留请求身份、输入消息、逐题
`request_seed`、响应 schema 与实际 runtime 记录，并确保 batch/shard 顺序不改变采样
随机流。正式跑前建议先从每个 panel 取 1–4 条做接口 smoke；smoke 响应不能混入正式
响应文件。

参考 HF runner 的加载 kwargs 只接受缓存、设备、并行和 kernel 等环境项，避免意外覆盖
权重、tokenizer 或 generation 语义；若服务器改用自己的 backend，可自由实现同一科学
合同，不要求照搬该 allowlist。

全部请求完成后：

```bash
python -m j4a_evidence score \
  --request-dir artifacts/requests \
  --response-dir artifacts/responses \
  --output-dir results/run_001
```

scorer 会写 `report.json`、`report.zh.md` 和逐题 `records.jsonl`。

## 请求和响应合同

backend 只能把每条 request 的 `messages` 发给模型，不能把 metadata 或
`scorer_only/` 内容放进上下文。每条 response 至少包含：

```json
{
  "request_id": "...",
  "sample_id": "...",
  "root_id": "...",
  "profile": "thinking_on",
  "condition": "predicted_query",
  "messages_sha256": "...",
  "request_seed": 123,
  "raw_text": "...",
  "answer_text": "...",
  "runtime_error": null,
  "truncated": false
}
```

同名 `.meta.json` 记录模型/revision、无 adapter、完整 generation profile、配置与请求/
响应身份以及真实 runtime。
`answer_text` 必须恰好等于 `raw_text` 按登记规则去掉原生 thinking 段后的结果。若服务
API 把 reasoning 与 final 分开返回，应把二者忠实序列化为 `reasoning + </think> + final`
（或在 reasoning 不可得时令 `raw_text = final`）；不能从解释文字里搜索一个“看起来
正确”的 JSON，也不能修复字段和值。

缺失响应或基础设施 `runtime_error` 表示固定 panel 尚未跑完，应补齐同一 request 后再
评分；模型正常返回的非法、空白或截断答案计错，不能按答案内容重试。

## 结果怎么解释

- 主结论只看 `thinking_on / predicted_query` 的 root-macro full exact。
- `oracle - predicted` 大：提示优先排查 predicted 结构化接口或上游证据聚合，但不单独
  证明 JEPA dynamics 是唯一瓶颈。
- oracle 也低：LLM 对规则说明、JSON 或证据推理本身有问题。
- `predicted - h2_only` 大：说明 t0、t1 早期字段对结果有用；它本身不证明模型完成了
  完整因果转移推理。
- thinking-on 高、off 低：能力依赖原生推理工作点；由于两者解码和预算不同，只能作
  描述性诊断。
- 八个 private probe 检查输出 DSL 的执行语义；在当前四规则空间中，它不是第二项
  独立能力。

低准确率不是启动门或停止门。真正无效的是数据泄漏、错配、错误模型/精度/量化、漏
响应、未解决的基础设施错误或评分分母变化。
