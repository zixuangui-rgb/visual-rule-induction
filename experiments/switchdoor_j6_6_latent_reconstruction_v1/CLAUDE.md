# 服务器执行任务：J6.6

请先阅读 `EXPERIMENT_PROTOCOL.zh.md` 与 `config/experiment.json`，再把参考实现适配
到实际服务器。

## 不可改变

- 只比较 `alignment_only` 与 `alignment_plus_latent_reconstruction`；
- 对照必须复用suite registry的`common.global16_reference`，不得在本包重训或替换；
  treatment与该对照逐seed共享raw global16初始化、data order、规则SFT与评分；
- decoder 只读 pre-time/action 的16个base token，重构原始 `[49,768]` latent；
- 禁止 RGB、target skip、time/action 或标签进入 decoder；
- 重构loss先在每条记录内平均history frames，再按core给出的root/family权重归约；
- 重构只存在于两轮alignment，进入五轮规则SFT前删除并冻结projector；规则SFT只训
  相同rank-16 LoRA；
- alignment/final checkpoint按plugin合同提交逐文件组件角色；final不得包含decoder；
- 三个配对seed全部完成后才进入共同confirmation；
- 不设置能力阈值或因低分停止。
- 共同模型、encoder、数据、训练schedule、规则损失与评分以共享suite config为唯一
  执行事实源；method config不得覆盖这些字段。

## 可以适配

依赖/API、模型加载、GPU拓扑、路径、缓存、分布式方式、attention backend、精度、
microbatch、梯度累积和不改变数学语义的性能优化。

## 最终交付

请保留实际配置与环境、数据/latent身份、每个seed与arm的checkpoint身份、原始逐root
评分、聚合报告、重构诊断、所有偏差和失败样本。不得只提交汇总截图。
