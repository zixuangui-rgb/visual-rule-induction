# 服务器 Agent 交接：SwitchDoor J4B

## 任务

在 J4A 正式 `records.jsonl + report.json` 产生后，构造并完成 J4B 固定 panel，运行
同一个裸模型，评分并保留原始输出、run metadata、`report.json`、`report.zh.md` 和
`records.jsonl`。

本轮唯一问题是：仅改变显式 supplied rule 时，LLM 的一步门状态预测是否按规则改变。

## 不可静默改变的科学项

- 使用 `config/experiment.json` 注册的模型 checkpoint、adapter/训练状态和数值状态；
- J4A 来源只取 `thinking_on / predicted_query`，不能按答对情况挑 sample；
- 冻结的 16-root、C0–C3 完整 source subset；
- 两个 probe、五种 context 和 640-request 固定分母；
- 模型只能收到 public row 中的 `messages`，不能收到 context、gold、ID 或 scorer 数据；
- 五种 context 使用同一推理 profile，每题新上下文、单次 completion；
- 非法模型答案保留计错，不按内容重试；基础设施错误只补原 request；
- 主指标、root 统计单位、J4A invalid 的双分母处理和结论边界；
- 不设置性能 hard gate，不因低分自动停止冻结 panel。

若必须改变上述内容，请记录为新协议版本或明确协议偏差，不能继续沿用 J4B v1 名称而
不说明。

## 可以根据服务器环境调整

- 安装方式、依赖版本和兼容 patch；
- HF、vLLM、SGLang、服务 API 或其他等价 backend；
- 单卡、多卡、tensor parallel、batch、shard 和启动方式；
- CUDA、attention、cache、路径、容器、Slurm 与断点保存；
- 不改变 messages、模型状态、generation 语义与评分分母的性能优化；
- 自定义 runner 的响应字段与日志细节，只要保留 README 所列最小身份并生成兼容
  run metadata。

不要因为本参考 runner 是逐请求实现，就把单卡或逐条执行当作科学要求。

## 开始前最低检查

1. 运行 config、source audit 和核心测试；
2. 确认 J4A report/records 完整且来自正式主条件；
3. build-panel 后检查 640 request、16 root、每 context 128 条；
4. 人工查看少量 public messages，确认没有条件名、答案或私有 ID；
5. 用 mock 只做接口 smoke，不把 mock 报告当模型结果；
6. 冻结实际 backend/model/profile 记录后开始完整推理。

## 必须交付

- 实际运行环境与模型身份说明；
- 完整 public requests、response rows 与 response metadata；
- scorer 生成的三个结果文件；
- 任何环境适配和协议偏差；
- 对结果的有限解释，不扩展为 JEPA 优越性、规划或 ARC-AGI-3 结论。
