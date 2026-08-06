# 服务器 Agent 交接：SwitchDoor J5B

## 正式运行已经完成时

如果用户说明 J5B confirmation 已经完成，本轮不要重新运行 Qwen，也不要重新训练或
生成 evidence。请优先执行 [SERVER_CLOSEOUT_REQUEST.zh.md](SERVER_CLOSEOUT_REQUEST.zh.md)：
在服务器本地保护并读取正式工件，补齐 fixed-decoder、decoder×LLM 和 discordant-case
机制诊断。服务器不需要 push 或交付原始附件；最终只生成一份自包含的
`J5B_CLOSEOUT_RETURN.zh.md` 供用户手动传回。该收尾要求0次新增模型调用，且不能改写
原正式结果。

## 你的任务

按 `switchdoor-j5b-matched-predicted-rule-v1` 完成 development 联调和 confirmation 正式运行。核心比较只有：

```text
predicted_query_matched vs observed_query_matched
```

它测量冻结 predictor 插入真实 observation→probe→structured evidence→冻结 Qwen 接口后造成的规则 exact 损失。没有训练、LoRA、RGB 臂或 checkpoint 选优。

先读：

1. `config/experiment.json`：唯一机器可读科学事实源；
2. `EXPERIMENT_PROTOCOL.zh.md`：研究设计和结论边界；
3. `README.zh.md`：最短命令和文件导航。

## 必须保持不变的科学合同

- development 8 roots、confirmation 64 roots，每 root 恰有 C0–C3；
- 两条件共用 sample/root/Q0/两次 INTERACT，均为三条同 schema 记录；
- predictor 2026073101/02/03 与 probe 2026072901/02/03 按顺序一一配对；
- observed 必须来自真实 Q0/Q1/Q2 经同一 encoder/probe，不能直接从 scorer gold state 生成；
- predicted 只能使用 H0/H1/H2、支持动作、Q0 和 query actions，不能看到 Q1/Q2；
- V-JEPA、predictor、probe、Qwen、prompt 和 generation profile 的冻结身份；
- 同一样本两条件共用 request seed，单 completion，无内容重试；
- 严格 JSON、非法/截断计错、固定分母、paired-root bootstrap；固定 BFS projection 含 oracle gold-shortest action-count 判据，不能改写为普通环境成功率；
- confirmation 不参与 prompt、checkpoint、pairing、decoder 或评分选择；
- `performance_gate=null`：低分或 CI 跨 0 不能中止实验。

如果这些项必须改变，请明确记录协议偏差或创建新协议，不要静默沿用 J5B v1 名称。

## 可以自主适配的工程项

你比本地包更了解服务器。可以按实际情况选择兼容 Python/torch 版本、CUDA、GPU 数量与拓扑、batch、并行/sharding、attention backend、vLLM/Transformers/SGLang、绝对路径、cache、容器、scheduler、日志和启动方式。不要为了匹配示例而限制为单卡。

参考代码是可运行科学实现，不是假设服务器环境的部署脚本。若上游 V-JEPA API 与冻结 commit 的实际接口略有差异，可以修复 adapter；必须保持 checkpoint/source 身份、预处理、7×7 pooling、feature dtype round-trip、predictor 架构和 probe 输出语义不变，并记录修复。

本包自身只安装 `j5b_matched`；它还依赖仓库共享的 `visual_rule_baseline`。可设置 `PYTHONPATH="src:../../src"`，也可在服务器以等价方式安装两者。V-JEPA 大型源码/checkpoint 不随包提交，由服务器路径提供并现场核验。predictor/probe 已随包提供，先运行 `materialize-assets` 解码和验 hash。

## 推荐执行顺序

```text
summary + tests + formal data audit
  -> materialize predictor/probe assets
  -> prepare hash-matched V-JEPA source/checkpoint
  -> export + audit development evidence
  -> build development panel
  -> connect real frozen Qwen backend and finish 64 development requests
  -> fix engineering-only issues
  -> export + audit confirmation evidence
  -> build confirmation panel
  -> finish all 512 confirmation requests
  -> score, preserving raw artifacts and environment/deviation notes
```

完整命令见 README。`export-evidence` 会生成主两条件和不调用 Qwen 的 diagnostics；`build-panel` 会重新审计数据、evidence 和 history-mask；`score` 还会重新审计所有正式来源和响应身份。

development 的分数不能用来改变科学项。可以修的只有依赖、加载、batch、transport、seed 透传、output token/truncation metadata 和答案后缀提取等工程接口。基础设施错误修好后补同一 request；不要按模型内容 retry。

## Adapter 合同

`config/runtime.example.json` 只示范科学 binding，不规定硬件。参考 runner 的 `per_request` adapter 接收一个 public request 和 runtime context，返回：

```json
{
  "request_id": "原请求 ID",
  "input_sha256": "原输入 hash",
  "request_seed": 123,
  "raw_text": "模型完整解码文本",
  "answer_text": "按冻结规则抽出的 think 后缀",
  "truncated": false,
  "output_tokens": 42,
  "request_seed_applied": true,
  "runtime_error": null,
  "usage": {"input_tokens": 100, "output_tokens": 42},
  "backend_metadata": {}
}
```

batch adapter 返回同 schema 的完整序列。也可以绕过 runner，但 `responses.jsonl`、`run_meta.json`、request/input identity、seed 和截断语义必须相同。凭证不要写入产物；runner 会遮蔽常见 credential 字段并保留普通 token 计数。

## 必须保留的交付物

- 使用的冻结 config 与实际环境/协议偏差说明；
- development 与 confirmation 的 evidence、diagnostics、receipt；
- 两个 panel 的 manifest、public requests、private index；
- 完整 responses 与 run metadata；
- `confirmation_report/report.json` 和 `scored_records.jsonl`；
- 运行日志中足以定位基础设施失败的信息，但不包含密钥。

不要把单元测试、fixed decoder 或 mock 写成真实 Qwen 结果。不要把 observed reference 称为可部署路径，也不要把结果扩写为 JEPA 优于 RGB、LLM 学会规划、端到端世界模型或 ARC-AGI-3 成果。
