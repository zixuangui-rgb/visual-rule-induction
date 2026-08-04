# Switch-Door RGB 模型新鲜数据确认实验

这个文件包不训练模型。它用一组在推理前生成并冻结的新题，检验服务器选择的
`candidate_model` 是否真的能从动态 RGB 历史中识别并使用 Switch-Door 隐藏规则，
同时用预先声明的 `reference_model` 提供配对参照。

本包不预设模型家族、参数量、训练方式、processor、推理后端、数值精度、量化方式
或 reasoning 模式。服务器在 `runtime.json` 中选择这些工程与模型项，并必须在生成
confirmation 数据前冻结它们。机器可读的科学事实源是
[`config/experiment.json`](config/experiment.json)；科学解释见
[`EXPERIMENT_PROTOCOL.zh.md`](EXPERIMENT_PROTOCOL.zh.md)，执行边界见
[`CLAUDE.md`](CLAUDE.md)。

## 本实验固定与不固定的内容

固定的是研究问题、896-salient-operational 视觉输入、prompt、Frame/Action 顺序、
panel、样本量、配对关系、固定分母、指标、新鲜性审计和 rule-use 设计。正式运行
没有准确率硬门，低分也要完成预定对照并报告。

不固定的是服务器的模型选择、processor 实现、后端入口、依赖、设备、并行方式、
路径和缓存。`candidate_model` 与 `reference_model` 必须共享同一 generation profile、
可见输入和输出预算；两者的实际身份和接口分别记录，不能在看到本实验结果后再替换。

## 文件结构

```text
switchdoor_rgb_model_confirmation_v1/
├── README.zh.md
├── EXPERIMENT_PROTOCOL.zh.md
├── CLAUDE.md
├── config/
│   ├── experiment.json
│   └── runtime.example.json
├── prompts/
├── src/rgb_model_confirmation/
├── tests/test_contract.py
├── examples/
└── pyproject.toml
```

本包复用父仓库已经核验过的 Switch-Door 执行器、896 salient renderer 和固定分母
scorer。参考代码定义输入输出合同和审计逻辑；服务器 Agent 可根据实际模型与环境实现
或替换推理 backend，但不能改变科学条件。冻结 binding 会分别计算模型身份、推理
接口、backend 与 generation profile 的哈希；响应行必须回报对应的
`backend_id`/`backend_sha256` 和其他身份哈希。

### 最小 backend 合同

`runtime.json` 的 `backend.entrypoint` 使用 `module:function`。参考 runner 以关键字参数
`condition_role`、`condition_binding`、`generation_profile` 调用这个 factory。返回对象须有：

- `describe()`：返回与 binding 一致的 `backend_id`、`backend_sha256`、
  `model_identity_sha256`、`inference_interface_sha256`、
  `generation_profile_sha256`；
- `generate(request)`：每次只处理一个全新请求。`request` 含 `request_id`、task、
  完整 prompt、按时间排序的绝对 `frame_paths`、actions、rule-use 的结构化输入和固定
  输出预算；返回 `raw_text`、`answer_text`、`observed_image_count`，可附有限 JSON
  metadata。

backend 负责把这份语义请求转换成实际模型 API，并真实统计进入接口的图片数；核心
runner 负责路径安全、调用前后输入哈希、请求身份和响应 schema。服务器若替换整个
runner，也必须产生同一合同的响应，且逐题使用新上下文。允许复用已加载的模型权重，
不允许复用上一题的对话或 KV cache；实际隔离方式写入
`inference_interface.request_context_management`。

## 一次正式运行的顺序

1. 安装父仓库和本包，运行模型无关测试。
2. 复制 `config/runtime.example.json` 为工作目录中的 `runtime.json`，填写
   `candidate_model`、`reference_model`、共享 `generation_profile` 和真实 source roots。
   示例中的必填值故意为 `null`；未填或仍是 `record-...` 等占位文字时，binding
   必须失败，避免把模板说明误当成真实实验身份。
3. 对 candidate 在本次确认前看过的全部训练、开发、旧评测和选择数据建立 source
   overlap index。若还要声称 reference 也在严格新鲜数据上比较，则 index 必须改用
   两者可见数据的并集。只有所声明范围确实穷尽后，才可设置
   `source_data_complete_attested=true`。
4. 在生成数据前绑定两个条件、接口、backend、generation profile 与 source index。
5. 生成并审计 confirmation 数据；先完成数据冻结，再进行任何模型推理。
6. 两个条件都运行四个规则识别 panel：`fresh_main`、`visual_ood`、
   `final_frame_only`、`empty_visual_evidence`。
7. 用 `candidate_model` 在 fresh-main 的冻结输出构造 rule-use panel，并仍由同一
   candidate 推理。
8. 完整评分并交回原始输出、runtime、数据审计、JSON 结果和 Markdown 报告。

参考 indexer 读取每个 source root 下登记的 `public/*.jsonl` 与
`scorer_only/*.jsonl`，记录 manifest 路径、行数和文件哈希。旧数据格式不同或存在
嵌套 manifest 时，应适配读取层并证明没有遗漏，而不是移动或忽略文件来绕过审计。
访问模型所需的凭证必须由服务器环境或凭证存储提供，不能写进 runtime 或回传产物。

## 参考命令

在本 README 所在目录执行。依赖组合和并行启动方式由服务器选择。

```bash
python -m pip install -e ../.. -e ".[test]"

# 不做 editable install 时，也可由服务器设置等价源码搜索路径。
export PYTHONPATH="$PWD/src:$PWD/../../src${PYTHONPATH:+:$PYTHONPATH}"

python -m rgb_model_confirmation validate-config

python -m rgb_model_confirmation index-source \
  --dataset-root /actual/data/seen/by/the/candidate \
  --dataset-root /actual/dev-or-old-eval/also-seen/by/the/candidate \
  --output work/source_index.json

python -m rgb_model_confirmation bind-runtime \
  --runtime work/runtime.json \
  --source-index work/source_index.json \
  --output work/runtime_binding.json

python -m rgb_model_confirmation build-data \
  --runtime-binding work/runtime_binding.json \
  --source-index work/source_index.json \
  --output-dir work/data
```

规则识别可按任意合理方式分片并行。参考调用是：

```bash
python -m rgb_model_confirmation infer \
  --requests work/data/public/fresh_main.jsonl \
  --dataset-root work/data \
  --runtime-binding work/runtime_binding.json \
  --condition-role candidate_model \
  --output work/responses/fresh_main__candidate_model.jsonl
```

对四个规则识别 panel 分别运行 `candidate_model` 与 `reference_model`，文件名统一为
`{panel}__{condition_role}.jsonl`。配置中的请求数是科学工作量，不规定串行、单卡或
具体调度器。

主集完成后：

```bash
python -m rgb_model_confirmation build-rule-use \
  --source-labels work/data/scorer_only/rule_use_sources.jsonl \
  --main-candidate-responses work/responses/fresh_main__candidate_model.jsonl \
  --public-output work/data/public/rule_use.jsonl \
  --private-output work/data/scorer_only/rule_use.jsonl

python -m rgb_model_confirmation infer \
  --requests work/data/public/rule_use.jsonl \
  --dataset-root work/data \
  --runtime-binding work/runtime_binding.json \
  --condition-role candidate_model \
  --output work/responses/rule_use__candidate_model.jsonl

python -m rgb_model_confirmation score \
  --dataset-root work/data \
  --responses-root work/responses \
  --runtime-binding work/runtime_binding.json \
  --output-json work/results/results.json \
  --output-markdown work/results/REPORT.zh.md
```

## 快速自检与正式证据

`build-data --smoke-roots 4` 只检查代码链路，输出标记 `formal: false`；正式 scorer
默认拒绝它。`mock-responses` 生成的行带 `mock: true` 和
`evidence_eligible: false`，也不能作为模型证据。

模型已经返回的空文本或非法答案保留在固定分母中并记错，不得重试来“修答案”。若
OOM 或进程中断导致 response 行根本不存在，则运行尚未完成，只能补跑同一个固定
request。数据泄漏、不可解题、图片/动作错位、条件身份变化、响应缺失和 scorer
自检失败属于有效性问题；准确率低不属于停止理由。

参考 runner 在每道题完成后原子更新该 shard 的输出文件；再次使用同一输出路径时，
会先复核既有行的请求、输入和 runtime 身份，只调用仍缺失的 request。并行 worker
必须使用不同 shard 输出文件，最后再合并；不要让多个进程同时写同一路径。

这里的“单次 completion”指不做 best-of-n、失败答案重试或答案修复。若进程恰好在
模型已返回但检查点尚未落盘的极短窗口崩溃，普通文件系统无法证明远端是否已处理该
请求。严格运行应由 backend 使用 `request_id` 幂等，或使用已登记 seed 的确定性重放；
否则该 shard 的恢复事实必须报告，不能把可能发生的第二次随机采样隐瞒成严格单次调用。

推理 wrapper 必须在每次调用前从实际图片字节、动作和 panel 重算
`observed_input_sha256`，并核对它等于已登记的 `input_sha256`。分片必须按固定 seed
和 `request_id` 做稳定哈希，不能按 JSONL 行号直接取模，以免类别或 context 与某个
worker 系统性混杂。

## 多个 candidate 的正确用法

当前 binding 和 scorer 一次只支持一个 `candidate_model` 与一个 `reference_model`，
但两者可以是服务器选择的任意模型；换模型时新建 runtime/binding，不改科学代码。
因此本包直接支持任意多次“两模型配对运行”，不声称已经实现一个 N 模型 suite。

若只想确认每个 candidate 自身是否能读规则，可分别运行，每次以该 candidate 看过的
数据建立 source index。若要声称多个模型在严格相同且对所有模型都新鲜的题上横向
比较，当前包还需要服务器另加 suite 层：在任何数据生成前冻结全部对象，以所有对象
可见 source roots 的并集只生成一套 fixed requests，并把各 pair binding 与该 suite
manifest 绑定。没有这层扩展时，不得把若干独立 pair run 写成严格 N 模型配对比较。

若这批 confirmation 结果被用于选择模型或 checkpoint，它对被选对象就不再是独立
确认集。最终主张需要另建一批从未用于选择的新鲜数据。探索性比较可以保留，但必须
明确标注其选择用途。

## 必须交回的产物

- 实际 `runtime.json` 和冻结后的 `runtime_binding.json`；
- `source_index.json`、source 数据来源与完整性说明；
- `data/dataset_summary.json` 和 `data/audit_report.json`；
- 每个 panel、每个 condition role 的原始 JSONL；
- rule-use 的公开请求与私有标签；
- `results.json`、`REPORT.zh.md`；
- 实际模型身份、接口、backend、依赖、并行方式、失败记录和协议偏离。

不要只交准确率截图，也不要删除 invalid 输出。
