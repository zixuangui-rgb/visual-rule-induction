# SwitchDoor J6.4：生成 + ITC + ITM 的多目标 projector 对齐

## 1. 唯一研究问题

J6.4 不更换 encoder、LLM、历史、token 数或下游规则训练，只检验：

> 在相同 observed-latent global-16 projector 和生成式对齐上，加入可由输入判定的图文对比（ITC）与图文匹配（ITM），能否提高未见 root 上的两字段规则恢复？

这是一个两臂配对组件实验。它借用 BLIP-2 的多目标思想，但不是 BLIP-2 或完整 Q-Former 的复现。正结果只能支持“该 ITC+ITM 组合有实践收益”，不能拆分 ITC 与 ITM 的各自作用。

共享模型、数据、seed、训练预算、顺序、prompt、评分与确认策略只以 shared core 的 `config/suite.json` 与 `prompts.py` 为执行事实源；本包 `config/experiment.json` 只冻结 ITC/ITM 方法变量，不复制共同数字。plugin 只核对 suite identity 与 recipe 合同，实际共同流程由 core runner 执行。

## 2. 与 suite 的关系

J6.4 只新增 `j64.multitask_qformer` 三个 seed checkpoint。对照是 suite 只训练一次的 `common.global16_reference`，不是本包另训的第二份 generation-only 模型。

每个 treatment seed 与相同 seed 的 common reference 配对：

- 同一 raw global-16 projector 初始化；
- 同一 train roots、alignment records、顺序和 optimizer update 数；
- 同一生成 loss、优化器与两阶段预算；
- 同一下游 rank-16 LoRA 规则 SFT；
- 唯一变化是 treatment 增加 train-only ITC/ITM heads 与两个辅助 loss。

common reference、J6.4–J6.8 共 21 个 checkpoint 全部冻结前，不得打开共同 confirmation。

## 3. 模型真正收到的输入

```text
8–11 张真实 RGB 观测
→ frozen V-JEPA
→ 每帧 observed [49,768] latent
→ global-16 projector + 时间/incoming-action embedding
→ 与普通文本动作按时间交错送入 frozen LLM
→ observable alignment answer 或两字段规则 JSON
```

规则训练和评估时，LLM 不得看到 RGB、结构化 observer/probe、gold state、root/split/hash、规则标签、candidate score 或 predicted latent。hard-negative 的 mutation metadata 只供训练侧构造配对，不进入模型可见 prompt。

## 4. 数据和独立单位

独立单位是 `root_family_id`。每个 root 含 C0–C3 四条使用同布局、初态和规则无关动作脚本的轨迹，完整平衡 mapping 与 response 两个因子。正式规模、四类 confirmation strata 与8–11帧历史均来自 suite common config。

alignment records 覆盖 scene、atomic state、spatial relation、transition 和 history summary。每条 record 必须包含：

- 可见 evidence 的身份与时间范围；
- 正确 observable semantic atoms；
- 每个可修改 atom 的 visible witness；
- 只引用全部 semantic atoms 的确定性 verbalization template；
- 不含 hidden rule 字段或答案捷径。

这些字段以及每题明确的 `question` 均由 suite core 从注册 J6.2 roots、三字段可观测状态与历史确定性派生。`frame_ids` 只允许宿主侧查找 latent；core 提供给模型路径的 payload 精确为本地 `frame_indices`、`incoming_actions` 和 `question`，backend 再按 frame ID 装载 latent，但不得把 frame ID tokenize。root、rule、record key、root-block key、target、atom和mutation都不得被拼进 prompt。没有问题文本的同帧多目标样本无效。

对齐样本按 root 等权，再在 root 内按 alignment family 等权。重复题或同一 root 的多个 atom 不是额外独立样本。

## 5. 两个 arm

| suite recipe | 生成 loss | ITC | ITM |
|---|---:|---:|---:|
| `common.global16_reference` | 1.0 | 0 | 0 |
| `j64.multitask_qformer` | 1.0 | 0.25 | 0.25 |

两臂的生成式目标完全相同。treatment 的 auxiliary heads 只在 alignment 阶段存在，不能写入 aligned-projector artifact，也不能进入规则 SFT 或推理。

### 5.1 单事实 hard negative

每个正例用 `(registered_seed, opaque_record_key)` 确定性选择一个已声明可修改、且在 visible evidence 中有 witness 的事实，再替换成一个明确错误值。负例必须：

1. 与正例使用同一个 root、同一份视觉历史与同一问题；
2. 只改变一个 observable atom；
3. 对当前可见证据确定为假；
4. 不依赖 hidden rule ID 才能判断；
5. 保持同一 verbalization template。

例如 `red_door=open → closed` 合法；没有拍到门却把 open 改成 closed 不合法。无法证明可判定的 record 必须在训练前修复，不能临时换一个更容易的负例。

### 5.2 Multi-positive ITC

visual 与 text 经过 train-only projection heads 后 L2 归一化。对一个 visual anchor，batch 内 canonical observable semantic key 相同的所有文本均是 positives：

text embedding 固定由同一个注册冻结 LLM 的 `hidden_states[-2]` 产生，只对 canonical observable target 的 token 求均值、L2归一化并 stop-gradient；不能临时换成最后层、整段prompt或另一个text encoder。

\[
L_{i\to t}=-\log \frac{\sum_{j\in P(i)}e^{s_{ij}/\tau}}
{\sum_j e^{s_{ij}/\tau}}
\]

再与 text-to-image 方向平均。两个方向都以 core 对每条 record 给出的 root×family `loss_weight` 归约 anchor loss，不能退化为 raw batch mean。这样既不会把不同 root 中语义相同的正确描述误当负例，也不会因 atomic record 更多而提高其权重。semantic key 必须覆盖完整 observable atoms 与 family，不能只用一个粗类别。

### 5.3 ITM

ITM scorer 接收 visual/text projected embedding、绝对差和逐元素积，分别对正确文本与上述单事实错误文本做等权二分类。正确/错误数量严格为1:1；positive 与 negative 各自先按同一条 record 的 core `loss_weight` 归约，再各占 ITM loss 的一半。

## 6. 训练与冻结

alignment 完整跑注册的2个epoch；规则 SFT 完整跑5个epoch。V-JEPA 与 LLM base 始终冻结；alignment 更新 projector 以及 treatment 的临时 heads；rule SFT 冻结 projector，只更新 LLM backbone 的 rank-16 LoRA。

低分、ITC retrieval 低、ITM 不收敛、恒猜或 treatment 变差都不是提前停止理由。服务器可改变 microbatch、梯度累积、设备拓扑和分布式实现，但窄 backend 必须逐批消费 core 提供的 prompt、schedule、loss reduction 与权重，不能重排、重采样或另定分母。最终 checkpoint metadata 与 identity 由 core 根据现场权重文件生成，backend 不得自行声明。

## 7. 评分与主结论

主对比为：

```text
j64.multitask_qformer - common.global16_reference
```

主指标是 `root_macro_single_factor_edge_exact`。四候选规则评分只读取 `switch_mapping` 与 `door_response` 的值 span，字段内先平均，再各占0.5；键名和JSON标点不贡献分数。

三个 seed 在同一 root 内聚合，置信区间以 root 为单位做配对bootstrap。full-rule、两个字段 exact、ITC retrieval、ITM balanced accuracy 与 hard-negative accuracy 都是辅助诊断，不能替换主指标。

结果解释：

- 规则主指标提升：支持本多目标对齐组合有帮助；
- ITC/ITM 提升而规则不动：会匹配描述不等于 LLM 能用 soft tokens 推规则；
- treatment 变差：说明在当前权重和数据下辅助目标与生成/规则目标冲突；
- 置信区间跨零：证据不足，不写成等价，也不临时增加训练直到显著。

## 8. 有效性失败与普通负结果

必须停止修复的情况：split/confirmation 泄漏；配对 arm 的可见输入、初始化、顺序或训练预算不同；hard negative 改变零个或多个事实；被修改事实无 visible witness；语义相同文本被当 ITC negative；临时 head 进入 rule checkpoint；冻结模型被更新；样本、seed 或原始输出缺失；非有限 loss/score；规则评分不再因子均衡。

普通负结果：准确率低、恒猜、ITC/ITM 指标低、treatment 比 control 差、某个 OOD 层差或 CI 跨零。这些都要完整运行并报告。

## 9. 服务器适配边界

不可改变：研究问题、common reference 身份、单一 treatment、数据划分、hard-negative 可判定性、loss 权重、两阶段预算、三个 seed、confirmation 隔离与评分。

可以适配：依赖版本、模型加载 API、缓存和输出路径、单/多卡、FSDP/DeepSpeed/Slurm、attention backend、microbatch、梯度累积、worker 和等价的 batch/vectorized 实现。实际环境与偏差写入最终报告即可，不以特定 GPU、绝对路径或 clean Git 作为启动门。
