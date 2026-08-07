# SwitchDoor J6：直接 JEPA latent 到规则的监督对齐

这个实验只回答一个问题：

> 不再把 RGB 图片或 probe 生成的结构化状态交给 LLM，而是把冻结 V-JEPA encoder 的真实观测 latent 经过可训练 projector 变成 soft tokens，LLM 能否据此恢复 SwitchDoor 的两项隐藏规则？

主输入是一条有序历史：

```text
H0 的 observed JEPA latent
→ 文本动作 INTERACT
→ H1 的 observed JEPA latent
→ 文本动作 INTERACT
→ H2 的 observed JEPA latent
→ projector
→ LLM
→ {"switch_mapping":...,"door_response":...}
```

LLM 不会收到 RGB、坐标、门状态、probe/observer JSON、规则类别、文件名、样本 ID 或评分信息。本轮也不使用 JEPA predictor。详细科学合同见 [EXPERIMENT_PROTOCOL.zh.md](EXPERIMENT_PROTOCOL.zh.md)，唯一机器可读事实源是 [config/experiment.json](config/experiment.json)。

## 包内内容

```text
README.zh.md                 最短导航与运行顺序
EXPERIMENT_PROTOCOL.zh.md    完整研究设计和结论边界
CLAUDE.md                    服务器 Agent 交接说明
config/experiment.json       冻结的科学合同
config/runtime.example.json  可按服务器修改的运行示例
prompts/                     两阶段固定任务说明
src/j6_direct_latent/        数据、latent、projector、训练、评估与统计
tests/                       核心合同和回归测试
upstream/source_roots.jsonl  小型确定性地图清单，不包含 PNG 或 latent
```

## 本地无模型核验

从本目录运行；共享 SwitchDoor 环境位于仓库根目录。

```bash
python -m pip install -e ../.. -e '.[test]'
pytest -q
python -m j6_direct_latent summary
python -m j6_direct_latent prepare-data \
  --output /tmp/j6_smoke_data \
  --smoke-roots-per-split 1
python -m j6_direct_latent audit-data \
  --data-dir /tmp/j6_smoke_data --smoke
```

正式数据目录必须为空；`prepare-data` 会渲染图片、现场重算可见状态标签，并核验每个完整历史只能对应一个规则。训练阶段才读取私有标签，模型输入构造器不会把这些字段拼入 prompt。

## 服务器执行顺序

1. 根据服务器现实安装兼容的 PyTorch、Transformers、PEFT、V-JEPA 2 依赖；复制并修改 `config/runtime.example.json`。
2. 不带 `--smoke-roots-per-split` 生成正式数据，并运行 `audit-data`。
3. 用固定 V-JEPA encoder 为所有正式帧提取 `[49,768]` observed latent，再运行 `audit-latents`。
4. Development：Stage A 在 `train` 上固定训练 2 epoch；以该 projector 初始化两条 Stage B recipe，在 `train` 上训练到 5 epoch并保存 1/3/5；逐个在 `dev/full_history` 上评分，用 `select-dev` 按预注册规则选出 recipe 与 epoch。
5. Final：选择冻结后，对三个注册 seed 分别从头训练。Stage A 和 Stage B 的 `train+dev` 训练以及后续所有 confirmation 评估都必须传入同一份 `select-dev` 输出，以绑定所选 recipe/epoch 和同一 data/latent identity。每个 seed 完整运行正常条件和四个诊断条件。冻结 encoder 的确定性渲染/latent 预处理可以事先完成，但 confirmation 标签或性能不能参与选择。
6. 保存原始 candidate scores、每题预测、按 root 聚类的报告、选择记录、训练元数据和实际环境说明；用 `summarize-confirmation` 汇总完整的 3 seed × 5 condition 面板。分数低或置信区间跨 0 也要完整保留，不触发停止。

参考训练入口如下；这是科学逻辑的可运行实现，不限定服务器必须使用它的单进程循环。执行 Agent 可以改为 DDP、FSDP、DeepSpeed 或其他等价后端，只要保持全局有效 batch、数据顺序角色、训练范围、候选集和评分合同。

```bash
python -m j6_direct_latent extract-latents --help
python -m j6_direct_latent train-reference --help
python -m j6_direct_latent evaluate-state --help
python -m j6_direct_latent evaluate-rule --help
python -m j6_direct_latent select-dev --help
python -m j6_direct_latent compare-reports --help
python -m j6_direct_latent summarize-confirmation --help
```

本实验没有性能硬门，也没有“必须单卡”的限制。代码只会对会破坏结论的泄漏、错配、错误模型身份、错误划分、缺失样本或非有限数值停止。
