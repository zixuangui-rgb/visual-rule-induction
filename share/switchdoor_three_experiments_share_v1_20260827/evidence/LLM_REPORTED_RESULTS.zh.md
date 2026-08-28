# J4C 结构化规则读取器：结果证据边界

## 报告值

| 输入路径 | full-rule exact |
|---|---:|
| `structured_observed_support` | 227/256 = **88.67%** |
| `structured_predicted_query` | 211/256 = **82.42%** |
| `direct_rgb_public_input` | **38.28%** |

## 当前证据状态

- observed 与 predicted 的数值在下游 J5A README 中有持久转录；该文件作为
  `source_documents/J5A_README_REPORTED_J4C_RESULTS.zh.md` 随包提供。
- direct RGB 38.28% 来自项目阶段汇总和分享者提供的实验表；当前工作区没有可据此独立复算
  的原始 J4C report/responses。
- J5A 源文档明确记录：本地没有服务器生成的原始 J4C `report.json`，因此正式来源绑定尚不
  完整。

所以本分享包允许表述：

> 服务器报告显示，在固定 Qwen3.5-9B 和配对任务上，结构化 observed/predicted evidence 的
> full-rule exact 分别为 88.67% 和 82.42%，报告的 direct RGB 对照为 38.28%。

不得表述为“本分享包已经独立复算并确认这些 LLM 数值”。

