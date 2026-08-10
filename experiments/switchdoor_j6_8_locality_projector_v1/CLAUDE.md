# 服务器执行任务：J6.8

## 不可改变

- 只比较global16与parameter-matched local16；global16必须复用suite registry中的
  `common.global16_reference`，不得在本包重训或替换；
- local16仅把配对learned query绑定4×4坐标并加入固定二维距离bias，仍读取全部49
  patch，不是硬window；bias置零时必须退化为global16相同计算；
- 不增加mixer、head、token、loss或训练预算；
- 同seed逐参数复制raw初始化，并保持data order一致；
- 两轮alignment后projector冻结，五轮规则SFT只训练相同rank-16 LoRA；
- 三个seed完成后共同confirmation，无性能门。
- 共同模型、encoder、数据、schedule、规则损失与评分只能取自共享suite config；
  method config不得覆盖。

## 可适配与交付

可调整依赖/API、GPU、路径、精度、batch、并行和数学等价attention。提交实际环境、
数据/latent身份、参数配对receipt、逐arm/seed checkpoint、逐root结果、聚合报告、
attention/token-cosine诊断和偏差说明。
