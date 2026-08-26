# SwitchDoor 单任务闭环 v1：本阶段目标

本文件只给出大目标拆分；正式数字和判据以 `config/experiment.json` 为准。

## 总目标

用两个最小、可归因的实验分别确认：真实交互历史能否形成可用规则，以及一个小 predictor
能否消费同一个 typed rule。先分开回答，再决定是否值得做未来联合协议。

## 小目标 1：共享基础资格化

完成真实逐动作 RGB 环境、D4 前具有结构变化的 topology roots、公开/私有防火墙、same/cross
twins、事实账本、typed rule、固定预算和 scorer。这个目标只建立实验有效性，不产生模型
能力结论。

## 小目标 2：实验 A——规则读取与跨关复用

只训练 Qwen3.5-9B Reader LoRA。用 Full Carry、Level Reset、Oracle Rule，以及 History Swap、
Typed Rule Flip，回答 L1 真实证据形成的 verified belief 是否降低 L2/L3 动作成本。下游使用
精确动力学与固定 planner，Reader 调用严格限于 L1 acquisition，避免把下游未登记 prompt、
Reader 失败和 predictor 失败混在一起。Reader assay 只做
训练见过的有限事件 prompt 功能 census；未见 canonical roots 上的闭环主结果不能被写成
Reader 对未见 history 的泛化。

## 小目标 3：实验 B——typed rule effect 执行

去掉 Reader，使用 oracle typed rule，只训练 tiny effect predictor。对完整有限语义表比较
rule-conditioned、容量匹配的 rule-blind 和 exact-next，确认模型输出是否随规则按正确方向
翻转。该结果是有限功能资格化，不是视觉或新布局泛化。

## 小目标 4：冻结评价与归因

A、B 分别完成固定 seed、全部登记条件和一次 confirmation/有限表 census；保留失败在分母，
输出 checkpoint、rows、trace、scorer 与 root-first 分析。根据结果定位问题在 Reader、规则
接口、predictor 还是固定控制器；有限 Reader/Typed Rule assays 单独做 exact census，不伪造
root 采样区间。

## 本阶段明确不做

- 不联合训练 Reader 与 predictor；
- 不训练视觉 encoder、planner、policy、value 或 RL；
- 不生成未来 RGB，不做长程 latent rollout 或 MCTS；
- 不做大规模超参/模型 sweep；
- 不宣称 JEPA 必要、开放规则发现、ARC-AGI-3 完成或一般世界模型能力。

若 A、B 各自证据充分，下一阶段才单独登记协议 C：冻结两者后做 learned 集成，不在本阶段
边做边改。
