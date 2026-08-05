# 给服务器 Claude Code 的 J4C 交接说明

## 任务

完成一个 inference-only 的 J4C 配对诊断：同一个冻结裸模型在同一批题上分别读取 direct
RGB、observed structured、predicted structured 和 oracle structured evidence，输出两字段
隐藏规则，并按 root 做配对评分。

先运行：

```bash
PYTHONPATH=src python3 -m j4c_evidence_paths validate-config
PYTHONPATH=src python3 -m j4c_evidence_paths audit-bundle
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m j4c_evidence_paths build-panel --output-dir artifacts/panel
PYTHONPATH=src python3 -m j4c_evidence_paths audit-panel --panel-dir artifacts/panel
```

## 不可改变的科学项

- 本轮是复用 J4A 64 roots 的 post-result 诊断，不是 fresh confirmation；
- 四条 active path、256题和1024次请求全部保留；
- 使用配置绑定的同一裸模型 revision，无 adapter、无新训练；
- 四路共享 thinking-on generation profile、combined cap 和 sample-paired seed；
- 不复用 J4A completion；
- runner 每次只把公开 request 的 `model_input` 交给模型；
- 图片按 H0/H1/H2/Q0 顺序完整进入 processor；
- 自定义后端也必须保持绑定 revision 的默认视觉预处理和默认 chat template：不得改
  resize/min-max pixels、角色包装或追加提示；
- 严格两字段 JSON，不修复答案；
- 截断、空白和非法输出计错；基础设施失败只补同一 request；
- `truncated` 当且仅当 `output_tokens >= max_new_tokens`；二者不一致是合同错误；
- root 是独立单位，主比较和主指标按配置执行；
- 没有性能门，不因分数低停止面板。

如果必须改变以上任一项，请记录为新协议，不要静默沿用 J4C v1 名称。

## 可以适配的工程项

可以自行决定 Transformers/vLLM/SGLang/API、依赖兼容版本、GPU 数与拓扑、并行、batch、
缓存、容器、Slurm 和输出路径。`run-hf` 只是顺序参考实现，不要求按它的设备策略运行。
自定义后端可以用自己的等价办法核验四张图确实被消费，不要求复用参考实现中的内部字段名。

若使用自定义后端，请消费：

```text
artifacts/panel/public/requests.jsonl
```

每条 request 的 `model_input` 含系统文字、用户文字和有序图片资产。`request_id`、
`input_sha256` 与 `request_seed` 是 runner metadata，不进入模型消息。图片 asset path/hash
只用于读取和核验二进制，不能拼进提示词。

响应字段见 `examples/response.example.json`。必须保存 raw/answer text、输出 token 数、
图片数、截断和 mock=false。输入 token 与延迟若后端确实无法提供可写 null，并记录原因；
scorer 会报告可得率。产生与 `scoring.score_panel` 校验项一致的 run metadata，可直接参考
`inference.run_reference_hf` 的写出格式。

## 运行与评分

可使用参考后端：

```bash
cp config/runtime.example.json artifacts/runtime.json
# 填写实际 backend_id 与兼容加载参数。
PYTHONPATH=src python3 -m j4c_evidence_paths run-hf \
  --panel-dir artifacts/panel \
  --runtime artifacts/runtime.json \
  --responses artifacts/responses.jsonl \
  --run-meta artifacts/run_meta.json
```

或用自定义后端生成相同合同。全部响应齐全后：

```bash
PYTHONPATH=src python3 -m j4c_evidence_paths score \
  --panel-dir artifacts/panel \
  --responses artifacts/responses.jsonl \
  --run-meta artifacts/run_meta.json \
  --output artifacts/report.json
```

最终交付 `responses.jsonl`、`run_meta.json`、`report.json`，并简要记录实际环境和任何不会
改变科学合同的工程适配。不要把本地测试通过写成真实模型实验完成。
