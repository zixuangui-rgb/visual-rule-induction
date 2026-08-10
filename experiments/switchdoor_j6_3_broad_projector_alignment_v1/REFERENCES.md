# 架构与训练依据

- [V-JEPA 2](https://arxiv.org/abs/2506.09985)：直接展示 V-JEPA encoder embedding 经 projector 接入现成 LLM，并讨论 MLP projector、attentive pooling 与其他视觉 token 压缩方式。
- [Multimodal Few-Shot Learning with Frozen Language Models](https://arxiv.org/abs/2106.13884)：连续视觉 prefix 可被冻结语言模型使用，但视觉到语言的 bridge 需要显式训练。
- [LLaVA](https://arxiv.org/abs/2304.08485)：先做 projector-only feature alignment，再做 instruction tuning；支持把“对齐”和“下游 SFT”分开检验。
- [MiniGPT-4](https://arxiv.org/abs/2304.10592)：仅靠窄对齐可能出现语言输出退化，第二阶段高质量视觉语言对齐能改善接口质量。
- [SpatialVLM](https://arxiv.org/abs/2401.12168)：空间关系与距离 supervision 可增强视觉语言模型的空间理解，支持本实验加入可验证的空间 QA。

这些工作支持接口形态和训练分阶段，不直接证明本实验的小规模合成数据、16-token projector 或隐藏规则任务一定成功。
