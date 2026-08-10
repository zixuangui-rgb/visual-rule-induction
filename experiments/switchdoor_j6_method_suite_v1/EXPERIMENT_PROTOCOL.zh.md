# J6.4–J6.8 共同实验协议

## 研究问题与固定主线

本 suite 问：在冻结 observed V-JEPA `[49,768]` 历史、Qwen3.5-9B、时间/action
编码、两轮公开 observable alignment、冻结 projector 后五轮 rank-16 LoRA 规则
SFT 和相同四候选评分都不变时，哪一种单独的 projector/alignment 干预最值得进入
下一轮？模型不接收 RGB、结构化状态、predicted latent、规则标签、root/split/frame
标识。Qwen 必须从配置所注册 revision 的原始 pretrained checkpoint 开始，不能预载
旧 adapter。输出只比较 `switch_mapping` 与 `door_response` 两个语义值。

唯一机器合同见 `../_shared/switchdoor_j6_method_core_v1/config/suite.json`：train/dev/
confirmation 为 2048/256/512 roots，四个 confirmation strata 各128 roots；训练 seed
为 2026081601/02/03。对齐每个 root/rule 派生 scene/atomic/spatial/transition/history
共9题；72条有效 batch 恰含两个完整36题 root block，先在 root×family 内平均、五个
family 等权，再对两个 root 等权。规则 batch 为32条、完整8个 C0–C3 quartet，两字段
各0.5。

## 五个主比较与21格

- `j64.multitask_qformer - common.global16_reference`；
- `j65.semantic_embedding - common.global16_reference`；
- `j66.latent_reconstruction - common.global16_reference`；
- `j67.global16_distilled_student - common.global16_reference`；
- `j68.local16_soft_grid - common.global16_reference`。

`j67.direct49_teacher`先保存两轮后的 alignment artifact，供同 seed student 现场重哈希
并作为冻结 teacher；teacher 随后也完成独立规则 SFT，用于压缩机制诊断。公共 control
只训练三次，不在五个方法包重复训练。

同 seed 的所有 global16 系方法必须加载同一份 raw projector 字节；local16 从该字节
逐 tensor 复制后只改变固定 locality 机制。direct49 因架构不同单独初始化。七个
recipe 的 rank-16 LoRA raw 字节、rule schedule 和 rule dropout/RNG stream 必须同 seed
一致。方法 head/teacher 加载不能通过消耗 RNG 改变这些起点。

## 评分、confirmation 与结论

主指标为 `root_macro_single_factor_edge_exact`。每个 seed 保持同一 root panel，先在
root 内平均三个 seed，再做 root macro 和5000次配对 root bootstrap；invalid/missing
不移出分母。正式 backend只返回 C0–C3 每个字段的 token log-likelihood，core现场按
字段内 token 平均、字段间0.5/0.5重算 argmax。

因此该95% CI表达的是“这三个注册训练 seed 的平均工作点”对未见 root 抽样的
不确定性；bootstrap只重采样root，不重采样三个seed，不能把它解释成对所有可能随机
初始化总体方差的估计。三个seed也不能当作额外独立样本扩大分母。

五个主比较复用同一 control 和同一 confirmation panel。当前协议不做 family-wise
multiple-comparison correction，因此每个区间只是各自预注册效应估计；不能因五个中
任意一个 CI 排除0就宣称“suite-wide confirmed winner”。按点估计选择下一轮方法只
是开发决策，同一 confirmation 不能再被称为独立确认。

该 panel 只能称为“对本 suite 的训练与选择隔离”。如果服务器确认其标签或结果已在
J6.2/J6.3或人工分析中看过，必须明确标记为 post-unblinding holdout，或按同一合同生成
fresh suite panel；不得无证据声称它在整个项目中从未解盲。

## 有效性失败与环境适配

数据/标签泄漏、错 root/split、错 encoder preprocessing、错模型/权重/初始化、teacher
错 seed、改 prompt/loss/schedule/分母、confirmation 提前参与选择、非有限计算属于
有效性失败。低准确率、方法变差或 CI 跨零不是停止门。

服务器可以适配 CUDA、依赖、路径、缓存、精度、GPU 拓扑、并行、microbatch 和等价
API。实际 model/revision/tokenizer/frozen scope 必须程序核验或明确记录为 trusted
server attestation；不能静默自报。TensorBackend 不得重新设计科学循环。
