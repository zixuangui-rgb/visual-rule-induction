# J0.5 v2 本地执行说明

## 不可改变的科学项

- `EXPERIMENT_PROTOCOL.zh.md` 中的唯一研究问题和结论边界；
- train/selection 图像数必须与旧 probe 相同；
- 同一 V-JEPA、池化、线性头、损失、优化器、步数和三个 seed；
- selection 与 confirmation 信息隔离；
- 新旧 head 只在同一静态 confirmation 图片上配对；
- 闭环四条件、固定分母、真实环境评分和 root 级统计；
- 无性能硬门，不能因低分跳过 confirmation；
- v1 目录和结果不可修改。

## 可以按本机情况调整

- CPU/MPS 设备；
- 特征 batch size；
- 缓存和日志路径；
- 不改变样本、输入、特征或训练数学目标的性能优化；
- Python 环境与兼容加载方式。

任何改变科学问题、数据角色、head 容量、训练量或评分分母的修改都必须登记为
新协议，不能静默沿用 v2 名称。

