# SwitchDoor J6.2：因子均衡、无状态锚定的 direct-latent SFT

本包实现 J6.1 诊断后的收敛修复实验：保留 frozen observed V-JEPA、长历史、每帧 16 个 soft token、时间和动作编码；彻底移除规则训练期间的 state head/loss/anchor；用一个 2×2 设计比较“三字段状态预对齐是否存在”和“LLM rank-16 LoRA 是否存在”。

```text
observed RGB history
→ frozen V-JEPA
→ [49,768] latent/frame
→ 16-token projector + time/incoming-action context
→ frozen LLM（可选 rank-16 LoRA）
→ {switch_mapping, door_response}
```

规则阶段的 LLM 不接收 RGB、结构化状态、probe/observer 文本或 predictor 输出。训练与四候选评分都只覆盖两个规则值并各占 50%，不会再被 JSON 固定外壳稀释。Stage A 另为每个 train/dev root 加一张不进入规则历史的 neutral-floor 观测，避免 `agent_on_switch=none` 首次出现在 layout-OOD confirmation；位置由注册 seed 与 root 确定性分散选择，避免固定左上角成为类别捷径。

## 文件导航

- `EXPERIMENT_PROTOCOL.zh.md`：唯一人类可读科学协议；
- `config/experiment.json`：数字、arm、seed、loss 与选择规则的唯一机器可读事实源；
- `CLAUDE.md`：给服务器 Agent 的执行边界与交付要求；
- `src/j62_factor_balanced/`：数据、projector、训练、评分和报告的参考实现；
- `prompts/`：规则与三字段预对齐 prompt；
- `tests/`：只覆盖会影响科学解释的核心合同；
- `examples/`：便于人工理解的非正式 smoke 样例。

## 最短开始方式

本包复用仓库根目录的 SwitchDoor generator/renderer，因此在本目录先安装根包，再安装 J6.2；服务器可按已有环境调整依赖安装方式：

```bash
python -m pip install -e '../..[image]'
python -m pip install -e '.[test]'
switchdoor-j62 validate-config --config config/experiment.json
python -m pytest -q
```

真实训练还需要 `.[server]` 中列出的模型依赖，或服务器已有的等价兼容环境；具体依赖版本、模型 cache、设备拓扑和分布式启动由服务器适配。

复制 `config/runtime.example.json` 并填写真实模型、V-JEPA、工作目录与 J6.1 数据索引路径。正式运行前先生成少量 smoke roots，人工检查历史可解性，再运行数据和 latent 审计。正式顺序是：

```text
生成全新 J6.2 train/dev/confirmation 并与 J6.1 做身份去重
→ 提取并核验 frozen observed latent
→ 用同一原始 projector 初始化建立 direct 与三字段预对齐起点
→ 在同一 dev seed 上跑完四个 2×2 arm 的注册 epoch
→ 按冻结规则选择唯一 arm/epoch
→ train+dev 上训练三个 final seeds
→ 用 `freeze-final-bundle` 冻结三个 checkpoint 的完整成员列表
→ 仅使用该 bundle 一次性评分 confirmation
```

`freeze-final-bundle` 只固定选择结果、三个注册 seed 与它们的实际权重成员；它不是性能门槛。`evaluate-rule --split confirmation` 必须提供这个 bundle，从而防止在后两个 final seed 尚未固定时提前查看确认集结果。

`extract-features --encoder-factory module:callable` 是服务器唯一必须自行适配的薄接口：factory 接收科学 config 和 runtime，返回带 encoder metadata 与 `encode(image_paths)` 的对象；`encode` 输出有限的 `[B,49,768]` 表示。服务器可按真实 V-JEPA API 实现，但不得改变配置中的 encoder、预处理、pooling 与 dtype 语义。

参考 CLI 表达单进程科学语义。服务器可以改成真实的 DDP/FSDP/DeepSpeed 实现，但不能只修改 world size 后让每个进程重复完整数据。允许适配的内容和不可改变的科学项见 `CLAUDE.md`。

## 重要边界

- Stage A 通过冻结 LLM 的三字段状态 JSON 语义值监督 projector；没有 classifier state head。
- Stage B 没有 state head、state loss 或 state anchor，只优化规则语义值。
- 四个开发 arm 全部运行；低分、恒猜或 LoRA 变差不是提前停止理由。
- 没有能力门控阈值。只对数据泄漏、身份重叠、输入错位、冻结模块被更新、比较失配或评分合同被破坏 fail closed。
- 代码是可运行参考实现，不把未知服务器的 GPU、CUDA、路径或启动方式写成科学条件。
