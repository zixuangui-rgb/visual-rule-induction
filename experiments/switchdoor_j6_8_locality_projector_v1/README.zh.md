# SwitchDoor J6.8：局部信息保持型16-token projector

本包只改变projector的空间归纳偏置：比较现有16个自由全局query，与同参数量的
4×4有序soft-grid query。两臂都读取全部49个JEPA patch、输出16个LLM soft
token；local16只给逐参数配对的16个learned query分配4×4坐标并增加固定二维距离
attention bias，不增加pooling支路、global mixer或训练预算。

```text
global16_reference
local16_soft_grid
```

两臂完成两轮可观测语义对齐后均冻结projector，再用相同rank-16 LoRA做五轮规则
SFT。数据、global16、损失、评分与共同confirmation由
`experiments/_shared/switchdoor_j6_method_core_v1`提供。模型/encoder/数据、schedule、
公共损失、预算和评分在执行时只从`request.suite_config`读取；传给backend的
`method_config`只含locality projector变量。

```bash
python -m pip install -e '../_shared/switchdoor_j6_method_core_v1[test]'
python -m pip install -e '.[test]'
switchdoor-j68 validate-config
python -m pytest -q
```

正式入口为`switchdoor-j68 train --help`与`switchdoor-j68 evaluate --help`。plugin在
训练前从同seed公共global16复制全部可训练参数并产生参数配对receipt；共享core负责
数据、2/5轮预算、确认授权与输出全集，runtime backend仅实现窄`TensorBackend`
张量接口，不得决定schedule、loss归约、trainable scope或receipt。confirmation运行
需同时传authorization、checkpoint registry和confirmation registry。
