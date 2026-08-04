# 服务器 Claude Code 入口

这是 J4A：用**裸的** `Qwen/Qwen3.5-9B` 读取冻结的结构化动态证据并输出两字段
SwitchDoor 规则。没有训练、LoRA、模型选择或性能门。

开始前依次阅读：

1. `EXPERIMENT_PROTOCOL.zh.md`；
2. `config/experiment.json`（唯一机器可读科学事实源）；
3. `README.zh.md`。

## 不可改变的科学项

- 模型 ID、revision、BF16、无权重量化和“无 adapter、无新训练”；
- 已提交的数据、root 子集、配对条件、thinking-on 主工作点和小型 thinking-off
  诊断；
- prompt 语义、两字段 DSL、每题新上下文、单次 completion、无语义修复；
- 每条 sampled request 使用其登记的 `request_seed`，不得让 batch/shard 顺序改变随机流；
- 固定请求分母、root 统计单位；缺失/基础设施错误须补齐同一请求，模型返回的非法/
  空白/截断答案计错；
- 模型只能收到 request 的 `messages`，不能收到 condition、sample/root ID、标签或
  private probes；
- 无性能 hard gate。低分或类别偏置不能成为跳过其余冻结条件的理由。

## 可按服务器现实适配的工程项

- Transformers 或服务 API、processor 接口和答案字段提取；
- attention kernel、设备数量与拓扑、batch、并行、shard、cache、路径、容器和调度器；
- 参考 `run-hf` 的实现。它故意保持简单，不要求逐题串行或单卡。

若替换 reference backend，仍需写出相同 response JSONL 与 `.meta.json` 合同，保存
`raw_text` 和按登记规则直接抽取、未经语义修复的 `answer_text`，并准确记录实际运行
配置。基础设施失败可对同一个固定 request 补跑；正式评分前必须完成全部固定请求。
不能因为答案非法而重试、筛选或改写。

`scorer_only/` 与 public request 分开是合作式防误用，不声称能抵御执行 Agent 的恶意
读取。请勿让这些文件进入模型上下文。
