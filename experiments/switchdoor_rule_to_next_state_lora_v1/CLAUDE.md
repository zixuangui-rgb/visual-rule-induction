# 服务器执行说明

目标：完成同一 Qwen3.5-9B 的 concurrent frozen-vs-direction-B-LoRA 对比，并输出可由
用户手动带回的完整结果。先读 `EXPERIMENT_PROTOCOL.zh.md` 和
`config/experiment.json`。

## 不可自行改变

- 32-cell 语义空间以及 12/4/16 划分；
- target 必须按公开 `state + supplied_rule` 生成；
- 单一 LoRA recipe、候选 epoch、tuning/final seed 角色；
- confirmation 不参与任何选择；
- frozen 与 LoRA 的 prompt、messages、thinking profile、decode seed 和固定分母；
- 严格 JSON、八条唯一 causal edge、主指标和无性能硬门；
- 缺失基础设施请求补齐，非法/截断模型答案保留并计错。

若必须修改这些项，请明确建立协议偏差或新实验，不能静默继续。

## 可以根据服务器适配

- Transformers/PEFT 或等价模型 API；
- 单卡、多卡、FSDP/DeepSpeed、sharding、batch 实现和启动方式；
- CUDA、依赖、attention backend、cache、路径、容器、调度器和日志；
- 不改变全局 effective batch、训练语义和模型状态的性能优化。

参考 HF backend 是清晰的起点，不是假定服务器必须逐行使用。任何适配都应在结果中记录
实际 model revision、precision、quantization、LoRA target modules、global batch、epoch、
optimizer steps、training seed 和 generation profile。

## 推荐执行顺序

1. 生成并审计数据，人工查看 examples 和若干 JSONL 行；
2. 运行核心测试和无模型 mock scoring；
3. 从同一基座、同一 tuning seed 分别独立训练 10/20/40 epoch 三个 adapter；
4. 只用 development holdout 选 epoch；
5. 合并 final train，用三个注册 seed 从头训练；
6. 在同一 backend 上运行 frozen 和三个 LoRA 的 confirmation 及 seen-state 诊断；
7. 完成固定分母后评分，不根据中途分数改变问题；
8. 输出一个 `REPORT.zh.md`，同时保留机器可读 `report.json`、原始 responses、selection
   、training metadata 与 `*_scored_cells.jsonl`。

LoRA target modules 不可凭字符串排除规则自动猜测。请根据服务器实际模型结构审计后，在
runtime 配置中显式填写 language-backbone prefix 及其全部 eligible linear modules；不得
任选子集，也不得包含 vision、connector、embedding 或 lm head。运行 LoRA inference 时，
同时传入对应 adapter epoch 和 training
metadata。正式 scorer 会拒绝 mock responses。

正式 `score-confirmation` 还需传入 development requests 与 10/20/40 三份 tuning
responses，供 scorer 现场复算并核对 selection。过程报告应明确记录 selection 在查看
confirmation 分数前已经冻结；代码只能核对 artifacts，不能制造认知意义上的盲测。

低分、满分、恒猜、parse 差、LoRA 持平或退化都是结果，不是停止后续注册条件的理由。

## 最终交回

服务器无需 push。请将所有观察和分析收敛到 `REPORT.zh.md`，其中列出对应 artifact 的
相对路径；用户会把该 Markdown 和必要结果文件手动传回本地。
