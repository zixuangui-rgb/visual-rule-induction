# 服务器执行任务：J6.7

先读协议与配置。完整运行三个arm；direct49 teacher的分数不是停止student的门槛。

## 不可改变

- observed JEPA latent是唯一视觉输入；
- `global16_baseline`必须复用suite registry的`common.global16_reference`；student与其
  同seed共享raw初始化和data order，不得重训或替换公共对照；
- direct49保留49个有序patch token，不做压缩；
- teacher alignment checkpoint先冻结，student只在公开可观测对齐任务上读取训练期
  candidate logit/hidden target；隐藏规则标签与候选不得进入蒸馏；
- student现场重哈希teacher artifact，并匹配suite/data/latent/alignment records/prompt/
  tokenizer/LLM身份；最终receipt记录teacher identity，不能只信自报hash；
- candidate KL候选严格取共享core给出的“gold + 全部注册单原子替换”，不是字段值
  Cartesian积；hidden只覆盖gold可观测值span；
- KL逐记录计算；hidden在记录内平均span；两者再按core的root/family权重归约；
- 不加入latent/RGB重构，不把teacher信息放进student输入；
- alignment后丢弃teacher连接、冻结全部projector；规则SFT只训练相同rank-16 LoRA；
- student final method metadata必须按plugin合同声明teacher未导出且不参与rule/inference；
- 三个seed与全部arm完成后才打开共同confirmation；无性能门。
- 共同模型、encoder、数据、schedule、规则损失与评分只能取自共享suite config；
  method config不得覆盖。

## 可适配与交付

可适配依赖/API、GPU、路径、精度、batch、分布式和绑定完备的teacher-target缓存。
提交实际环境与偏差、数据/latent身份、三臂逐seed checkpoint、原始逐root结果、KL与
hidden诊断、聚合报告和失败记录。
