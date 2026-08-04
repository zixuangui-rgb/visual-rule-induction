# 给服务器 Claude Code 的执行说明

## 任务

运行“Switch-Door RGB 模型新鲜数据确认实验”。本协议不训练模型，也不利用本次
confirmation 选择模型或 checkpoint。请先读 `README.zh.md`、
`EXPERIMENT_PROTOCOL.zh.md` 与 `config/experiment.json`，再按服务器现实实现高效
执行。

模型家族、参数量、processor、backend、精度、量化、reasoning 与部署方式均不由
本包预设。你需要把服务器选定的 `candidate_model`、`reference_model` 及其真实接口
写入 `runtime.json`，并在生成 confirmation 数据前冻结。

## 不可改变的科学项

- `required_selection_before_data=true`；不能先看新题结果再换模型、checkpoint、
  processor、prompt 接入、backend 或 generation profile。
- `candidate_model` 与 `reference_model` 都必须运行四个规则识别 panel，并共享相同
  prompt、图片、动作、顺序、输出预算和全局 generation profile。
- 896-salient-operational 视觉条件、prompt 内容与 Frame/Action 顺序不变。
- source index 覆盖 candidate 在确认前看过的全部训练、开发、旧评测和选择数据；
  fresh-main 的四类重叠检查必须为零。
- 数据选择保持 fixed-seed first-acceptable 顺序，并在任何推理前冻结；不得事后挑题。
- 一个 root 内 C0–C3 配对；`root_family_id` 是独立统计单位。
- panel、样本量、固定子集、输出 schema、固定分母与 root bootstrap 按配置执行。
- 每题新上下文；所有帧按时间顺序进入实际模型接口。
- 推理现场从实际图片字节和动作重算输入指纹，不能复制 request 自报哈希。
- 分片按固定 seed 与 request ID 哈希分配，不能直接按 JSONL 行号取模。
- 保存 `raw_text` 与 `answer_text`；已返回的空或非法答案计错，不修复、不筛除。
- rule-use 由 candidate 的 frozen fresh-main 输出构造，并继续使用同一 candidate。
- 没有准确率 hard gate；低分也要完成预定对照并报告。

如果 source 完整性、题目可解性、数据配对、条件身份或固定分母无法满足，停止正式
证据声明并汇报；不要悄悄降级条件。

## 可以按服务器环境适配的工程项

- 模型加载或服务 API、processor 与 backend 实现；
- 兼容依赖、设备数量与拓扑、batch、并行、编译和计算 kernel；
- 绝对路径、cache、容器、调度器和日志布局；
- 参考 `inference.py` 的加载、分片与调度实现。

runtime 每个 condition 的 `identity`、`inference_interface` 和 `backend` 都应真实可审计；
全局 `generation_profile` 记录实际 reasoning、解码和随机性设置。若使用自定义 backend，
可以替换参考插件实现，但必须产生相同响应 schema，准确回报实际 condition/interface/
profile 身份，并保留输入现场哈希检查。每条响应以 `condition_role` 标记条件，并回报
冻结 binding 中的 `backend_id`、`backend_sha256`、模型身份哈希、接口哈希与 profile
哈希；不要保留旧条件字段的别名。

凭证不属于实验产物。访问模型或服务所需的 token、认证代理和密钥必须通过服务器
环境或凭证存储提供，不能进入 runtime、binding、日志或回传文件。

旧 source data 若不是参考 schema，可以适配 indexer，但必须显式覆盖 candidate 看过
的全部数据并保留 public/private 对应及四种重叠语义。不要静默忽略嵌套 manifest。

## 多 candidate 情况

一次 runtime/binding 只对应一组 candidate/reference；当前 scorer 也只评分这一对。
换模型时新建 binding 即可，不要改代码。多个独立 pair run 不能自动宣称为严格的
N 模型配对比较。若确需后一主张，服务器应另建 suite manifest，在生成数据前冻结全部
对象，并用全部对象可见 source roots 的并集生成唯一 fixed request set，再把各 pair
binding 绑定到它。若这批数据被用于选择对象，必须标成探索性选择数据；最终被选对象
另需一批独立新题。

## 推荐工作顺序

1. 运行 `validate-config` 与 `pytest`。
2. 检查实际模型、source data 和 runtime，建立 index 并 bind runtime。
3. 用 `build-data --smoke-roots 4` 做仅限链路的自检。
4. 生成正式数据，确认 `formal: true` 与 `selected_overlap_count: 0`。
5. 选择高效并行方案；worker 写独立 shard，参考 runner 会逐题原子持久化并只恢复
   缺失 request，合并时拒绝重复 ID。
6. 完成全部规则识别 panel，再构造并运行 rule-use。
7. 运行 scorer，核对固定分母并生成报告。

不要增加性能门，不要要求 clean Git、特定设备、固定单卡或固定绝对路径。只有直接
保护实验有效性的检查才应 fail closed。

## 必须交回

交回 README 列出的 runtime/binding、source index、数据审计、原始响应、JSON/Markdown
结果和环境/偏离记录。若为服务器适配修改参考代码，也交回 patch 或 commit，并说明
修改属于工程适配还是改变了科学条件。
