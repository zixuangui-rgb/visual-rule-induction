# SwitchDoor J6.7：direct49 teacher → global16 student

本包把“JEPA→LLM对齐”和“49→16压缩”拆开检查：先训练不压缩的 direct49
teacher，再检验16-token student能否从teacher蒸馏到额外规则信息。

三个正式arm全部运行：

```text
global16_baseline
direct49_teacher
global16_distilled_student
```

teacher强弱是诊断，不是继续student的性能门。student只在可观测语义对齐阶段增加
两个训练期目标：同一公开任务候选答案的teacher分布KL，以及gold可观测值span的
LLM hidden-state对齐；隐藏规则标签不进入蒸馏，本包也不包含latent reconstruction。
其中候选集直接消费共享core注册的gold描述与全部单原子替换，不扩成多字段
Cartesian积，也不由backend根据规则答案临时生成。
对齐结束后所有projector冻结，三个arm都只用相同rank-16 LoRA进行规则SFT。

数据、global16、公共训练/评分和共同confirmation由
`experiments/_shared/switchdoor_j6_method_core_v1`提供。本包只实现direct49与蒸馏
目标。正式执行时共同模型/encoder/数据、schedule、公共损失、预算和评分只从
`request.suite_config`读取；传给backend的`method_config`只含teacher/蒸馏变量。

```bash
python -m pip install -e '../_shared/switchdoor_j6_method_core_v1[test]'
python -m pip install -e '.[test]'
switchdoor-j67 validate-config
python -m pytest -q
```

正式入口为`switchdoor-j67 train --recipe teacher|student --help`与对应`evaluate`。
共享core负责数据、36条/root公开对齐记录、2/5轮预算、确认授权和预测全集；runtime
中的backend仅实现共享core的窄`TensorBackend`张量接口，不能自行决定schedule、loss
归约、trainable scope或receipt。三个teacher必须先完成并留下包含alignment artifact
定位的`training_receipt.json`，student按相同seed显式绑定，不能按性能挑teacher。
confirmation运行还必须同时传authorization、checkpoint registry和confirmation
registry；三者由共享core核对。
