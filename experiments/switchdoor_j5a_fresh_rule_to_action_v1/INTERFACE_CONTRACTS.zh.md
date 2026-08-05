# J5A 服务器接口合同

本文件只规定会影响科学含义的输入输出边界。模型加载、GPU 拓扑、batch、并行、cache、容器和
绝对路径由服务器 Agent 适配。

## 1. J4C 结果回执

正式运行前必须给 `freeze-j4c-selection` 一份 J4C scorer 实际产生的 `report.json`。代码从文件
原始字节计算 SHA-256，并核对：

- `protocol_id= switchdoor-j4c-evidence-path-comparison-v1`；
- 相同的 Qwen3.5-9B revision 和完整 generation profile；
- 固定数据角色、labels SHA、四条注册路径、64 roots、256 samples；
- observed 227/256，predicted 211/256；
- 两项计数与逐类 64 个样本的 confusion matrix、sample exact、root-macro exact 一致；
- predicted−observed 的 scorer 内部 paired result 与报告一致，点估计为 −0.0625 且区间跨 0。

不接收手填 report hash，也不接收另一个人工维护的 frontend binding 文件。observed 前端的科学
spec 已在唯一机器配置中；`binding_id` 由该 spec 的 canonical JSON hash 确定性生成。

## 2. observed 前端工件与 parity 回执

三个冻结 probe head 以 `frozen_assets/probe_heads/*.pt.b64` 随包交付。服务器使用：

```bash
python3 -m j5_rule_to_action materialize-probes \
  --output-dir artifacts/probe_heads
```

解码后的三个 `.pt` 必须分别等于 `config/experiment.json` 中对应 seed 的 SHA-256。
大体积 V-JEPA source 和 encoder checkpoint 不在包内；它们的绝对路径由服务器决定，但 Git
commit 和 checkpoint SHA-256 必须与 config 一致。

`check-j4c-observed-parity --output <receipt.json>` 会核验上述工件，然后从 J4C 公开
`aligned_samples.jsonl` 与公开 PNG 重算 observed payload。它还会先核对 J4C
`data/source_receipt.json` 的协议、64 roots/256 tasks、C0–C3 计数、公开 aligned/frames hash
和已知 labels hash；这里只读取 receipt 中的 labels 身份，不打开 scorer-only 文件。不带
`--limit` 的正式模式必须看到
恰好 256 个唯一 sample，且全部 exact match，才原子写出机器回执。回执绑定 J5 protocol、
冻结 J4C report、selected path、observed frontend binding、J4C aligned-samples 文件身份、检查数和
exact 数：

```json
{
  "schema_version": 1,
  "protocol_id": "switchdoor-j5a-fresh-rule-to-action-v1",
  "path_id": "structured_observed_support",
  "checked_samples": 256,
  "exact_payload_matches": 256,
  "formal_full_parity": true,
  "j4c_source_receipt_sha256": "<sha256>",
  "j4c_aligned_samples_sha256": "<sha256>",
  "frontend_binding_id": "structured-observed-support-sha256:<spec_sha256>",
  "frontend_spec_sha256": "<spec_sha256>",
  "source_j4c_report_sha256": "<report_sha256>",
  "performance_gate": null,
  "valid": true
}
```

该 JSON 只能由 reference producer 写出，不允许手填或改写。它是可复核的来源/接口回执，
不是用于抵御恶意篡改的独立密码学证明。

development exporter 可不接回执或 J4C 数据包；confirmation exporter 必须显式传入
`--parity-receipt <receipt.json>` 和 `--j4c-package <j4c-package-dir>`。生成 evidence 前，exporter
既把回执的所有字段与当前冻结 config 复核，也现场重验 J4C source receipt，并重算该目录下
`data/public/aligned_samples.jsonl` 的 SHA-256，要求二者都等于回执中的
`j4c_aligned_samples_sha256`。exporter 在命令结果中返回回执文件的 SHA-256，供运行记录保留；
evidence JSONL 本身的行 schema 仍如下节所示。这个条件不检查 J5 得分，因此不是性能门。

## 3. observed evidence JSONL

每个 split 的每个 `sample_id` 必须恰好一行：

```json
{
  "schema_version": 1,
  "sample_id": "j5sample_<opaque>",
  "path_id": "structured_observed_support",
  "frontend_binding_id": "structured-observed-support-sha256:<spec_sha256>",
  "source_frame_sha256": ["<H0>", "<H1>", "<H2>"],
  "payload": {
    "schema_version": 1,
    "source": "anonymous_low_level_readings",
    "observer_count": 3,
    "observer_records": []
  }
}
```

`source_frame_sha256` 必须按 H0/H1/H2 排列，并逐项等于公开样本中的 PNG hash。Q0 像素不能传给
observer；producer 只读取 Q0 的公开 hash，重现 J4C 的 answer-neutral record 顺序。sample ID、
source hashes 和 binding ID 只用于连接和审计，构建 panel 时不会进入模型文本。

每条 observer record 精确为：

```json
{
  "record_id": "reading_00",
  "actions": ["interact", "interact"],
  "low_level_warnings": [],
  "scene": {
    "red_switch_cell": [1, 2],
    "blue_switch_cell": [4, 3],
    "red_door_cell": [2, 4],
    "blue_door_cell": [3, 1]
  },
  "trajectory": [
    {"t": 0, "agent_cell": [1, 2], "doors": {"red": "closed", "blue": "closed"}},
    {"t": 1, "agent_cell": [1, 2], "doors": {"red": "open", "blue": "closed"}},
    {"t": 2, "agent_cell": [1, 2], "doors": {"red": "open", "blue": "closed"}}
  ]
}
```

本轮冻结 probe 的 argmax 总能产生合法 7×7 cell 和 open/closed state。允许的 warning 只有
`object_position_collision` 和 `agent_switch_relation_unresolved`；它们表示低层读数内部不一致，
不能据 gold 修复。三条 record 必须分别来自三个 probe 的完整预测，禁止把不同 probe 的字段
拼成一条“最好看”的记录。

reference exporter 会现场核验：V-JEPA Git commit、实际导入的 V-JEPA Python 模块无本地改动、
encoder checkpoint SHA-256、三个 probe
seed/SHA、PNG 实际 SHA、visual condition、七个 state 字段和模型可见字段 allowlist。J4C parity
只读取公共 aligned samples 和图片，不能读取 `scorer_only`。

## 4. 模型请求

panel 对每个样本产生两条独立请求：

- `structured_observed_support`：只含上述匿名 payload；
- `direct_rgb_public_input`：按 H0/H1/H2/Q0 顺序含四张 RGB 和注册动作说明。

两条请求使用同一个模型 binding、generation profile、输出规则合同和该 sample 的 request seed。
path-specific prompt 只允许沿用 J4C 已冻结的 evidence 说明。一个请求不能同时包含两种路径，也不
能包含 `sample_id/root_id/path_id`、标签、任务目标、rollout 状态或 scorer metadata。

## 5. adapter 与响应 JSONL

参考 runner 从未跟踪的 `config/runtime.local.json` 读取 `module:callable`：

- `per_request`：`callable(request, runtime) -> result`；
- `batch`：`callable(requests, runtime) -> list[result]`。

服务器也可以替换整个 transport，只要每个 frozen request 恰好产生一条等价 response：

```json
{
  "schema_version": 1,
  "request_id": "j5a_<opaque>",
  "input_sha256": "<copied from request>",
  "request_seed": 123456789,
  "raw_text": "<complete decoded output>",
  "answer_text": "<frozen extraction result>",
  "truncated": false,
  "output_tokens": 20,
  "request_seed_applied": true,
  "runtime_error": null,
  "usage": {},
  "backend_metadata": {}
}
```

`answer_text` 必须等于 frozen extraction 规则从 `raw_text` 得到的后缀；scorer 会重新提取并核对，
不会搜索局部 JSON。`request_seed` 和 `input_sha256` 必须回传原值；`output_tokens` 为实际生成数，
`truncated` 严格等于 `output_tokens >= max_new_tokens`。正式 runner 不接受 mock。

唯一合法答案是一个没有额外 key 或解释文字的对象：

```json
{"door_response":"open_only","switch_mapping":"same_color"}
```

空白、非法 JSON、错误 schema 和截断属于模型答案并在固定分母内计错。网络中断、OOM、进程失败
等基础设施错误不应伪装成答案；保留 request identity，修好环境后只补齐原 request，再统一评分。

## 6. run metadata

正式 `run_meta.json` 必须绑定 protocol、confirmation panel/config/request/response hashes、实际
model binding、完整 generation profile、后端标识、seed 已应用、零 runtime errors 和
`mock=false`。工程环境可以另行记录，但不要写入凭据。development run 只能联调，正式 scorer
只接受 confirmation panel。
