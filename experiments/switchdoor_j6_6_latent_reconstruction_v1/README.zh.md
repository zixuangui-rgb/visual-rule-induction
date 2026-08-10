# SwitchDoor J6.6：JEPA latent 重构正则

本包检验一个单一问题：在相同的 observed-latent → 16 soft-token → LLM
规则学习流程中，训练期加入原始 JEPA latent 重构，能否保留更多对规则恢复有用的
信息。

正式比较只有两臂：

```text
alignment_only
alignment_plus_latent_reconstruction
```

第二臂在 projector 对齐阶段从**尚未加入时间和动作编码的 16 个基础 token**重构
每帧原始 `[49,768]` observed latent。decoder 没有 latent skip connection，不重构
RGB，并在对齐结束后丢弃。此后两臂执行完全相同的五轮因子均衡规则 SFT。

## 文件

- `EXPERIMENT_PROTOCOL.zh.md`：唯一人类可读科学协议；
- `config/experiment.json`：本方法变量的机器可读事实源；
- `CLAUDE.md`：服务器 Agent 的固定项和适配边界；
- `src/j66_latent_reconstruction/`：decoder、损失、共享核心适配和配置校验；
- `tests/`：形状、梯度隔离、无 skip、合同一致性测试。

数据、公共 global16 projector、规则损失、评分与 confirmation 注册由同仓库
`experiments/_shared/switchdoor_j6_method_core_v1` 提供。本包不复制这些事实。
正式执行时，模型/encoder/数据、schedule、公共损失、训练预算与评分只能读取
`request.suite_config`；传给服务器backend的`method_config`只含重构变量。

## 最短检查

```bash
python -m pip install -e '../_shared/switchdoor_j6_method_core_v1[test]'
python -m pip install -e '.[test]'
switchdoor-j66 validate-config
python -m pytest -q
```

正式入口为`switchdoor-j66 train --help`与`switchdoor-j66 evaluate --help`。共享core
负责数据、36条/root对齐记录、2/5轮预算、确认集授权和输出全集校验；本包plugin将
global16、重构decoder/loss hook交给runtime中的`backend_factory`。该backend仅实现
窄`TensorBackend`张量接口，不能自行决定schedule、loss归约、trainable scope或
receipt；checkpoint method metadata还必须按plugin合同证明训练期decoder未进入final
权重。confirmation运行需同时传authorization、checkpoint registry和confirmation registry。

真实模型加载、单卡/多卡、混合精度、batch 和调度方式由服务器适配；不得改变
两臂的数据、初始化、训练顺序、损失定义或一次性共同 confirmation。
