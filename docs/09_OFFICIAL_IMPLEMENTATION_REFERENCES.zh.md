# 官方实现依据与服务器兼容性检查

> 核对日期：2026-07-27
> 用途：给服务器 Claude Code 提供“哪些接口来自官方资料、哪些必须在目标环境现场验证”的最小证据链。本文不是依赖版本锁；正式版本与文件身份由服务器预检和 release lock 记录。

## 1. Qwen3.5-9B 的正式身份

本实验固定使用：

```text
model_id: Qwen/Qwen3.5-9B
revision: c202236235762e1c871ad0ccb60c8ee5ba337b9a
```

官方模型页把该 checkpoint 标记为 `Image-Text-to-Text`，模型概览写明它是带
Vision Encoder 的因果语言模型，语言模型参数量为 9B。官方 Transformers 示例
使用：

```python
from transformers import AutoProcessor, AutoModelForMultimodalLM
```

并把 `messages` 交给 `processor.apply_chat_template(..., tokenize=True,
return_dict=True, return_tensors="pt")`，再把得到的多模态张量传给
`model.generate`。

官方链接：

- [Qwen/Qwen3.5-9B 模型页](https://huggingface.co/Qwen/Qwen3.5-9B)
- [本实验固定 revision 的文件页](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)

这只证明官方仓库在该 revision 上存在相应配置和权重，不证明服务器当前缓存
完整，也不证明任意已安装版本的 Transformers 都兼容。`model-locks` 必须解析
这个精确 snapshot，并对权重、配置、tokenizer、Processor 和 chat template
实际字节逐文件哈希。

## 2. 正式图片消息格式

Hugging Face 的统一多模态消息格式规定：

- 远程图片：`{"type": "image", "url": "https://..."}`；
- 本地图片：`{"type": "image", "path": "/absolute/file.png"}`。

官方链接：

- [Chat message patterns](https://huggingface.co/docs/transformers/en/chat_content_patterns)
- [Multimodal chat templates](https://huggingface.co/docs/transformers/main/chat_templating_multimodal)

因此，本实验的本地 renderer 帧必须使用 `type=image, path=绝对路径`。不能只
看到 `input_ids` 就认为图片已被读取；兼容性 gate 必须确认 Processor 输出中
还存在实际视觉输入张量，例如当前实现常见的 `pixel_values`，并验证单图和
多图的视觉张量都非空。具体视觉键名可随兼容的 Transformers 实现变化，因此
代码检查的是“存在非纯文本的张量输入”，不是把某一个内部键名永久写死。
对多图还必须检查 `image_grid_thw.shape == (请求图片数, 3)`；否则九个 image
block 被静默缩成一张图时，仅凭非空 `pixel_values` 仍会产生假通过。
该要求只适用于消息中实际含图片的请求；Oracle-symbolic 等纯文本请求没有
视觉张量是正常行为，不能因此失败。

Qwen3.5 视觉模型还要求与 `input_ids` 等长的 `mm_token_type_ids` 来区分文本、
图像和视频。Transformers 自回归生成在追加纯文本 token 时为该张量追加 0。
本实验的两阶段 thinking continuation 必须复现这一语义，并对形状不匹配或
未知的 prompt-aligned 张量 fail closed：

- [Qwen3.5 模型接口](https://huggingface.co/docs/transformers/model_doc/qwen3_5)
- [Transformers generation 更新逻辑](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/utils.py)

正式输入仍须满足：

- 图片按 history 时间顺序出现；
- 每两个相邻 frame 之间只有协议中的一个 action；
- renderer 的 448×448 PNG 在进入 Processor 以前不由本项目预缩放；
- `add_generation_prompt=true`；
- G3/G3T 和全部 LoRA 路径使用 hard-switch non-thinking；
- G4 与 Stage A thinking-on 臂使用 hard-switch thinking；
- 不截断；
- `padding=longest`；
- 不 packing；
- 每条 episode 使用全新上下文。

## 3. 为什么不在本地猜死 Transformers/Torch 版本

Qwen3.5-9B 官方模型卡说明模型默认会产生 `<think>…</think>`，并通过
`chat_template_kwargs={"enable_thinking": false}` 提供 hard-switch
non-thinking；同时官方给出了 sampling 推荐。当前 v3 为隔离 hard switch，
两臂刻意固定 greedy、零 retry。Thinking-on 先生成到 `</think>`，然后沿
同一自回归前缀进入四候选答案约束。该选择只支持 fixed-decoder 因果比较，
不支持“官方最佳采样性能”声明。

Qwen 官方模型页当前明确提示 Qwen3.5 需要较新的 Transformers 实现，并同时
提示安装 torchvision 与 Pillow。另一方面，PyTorch/TorchVision 构建必须与
目标服务器的 driver、CUDA runtime 和集群安装方式匹配。本地无法看到这些
条件，所以本仓库有意：

- 固定模型 ID、revision、模型/Processor 资产字节和实际接口行为；
- 不在 `pyproject.toml` 中替服务器选择 Torch/CUDA wheel；
- 让服务器先做兼容性 smoke，再把实际包版本写入运行环境记录；
- 如果兼容性失败，修环境或报告 blocker，不换模型、不量化、不改输入语义。

这不是放松复现性。复现性由“科学输入 hash + 模型资产 manifest + Processor
接口 lock + 实际环境记录”共同提供，而不是由一个未经目标服务器验证的猜测
版本号提供。

## 4. LoRA 的官方实现边界

Hugging Face 的 PEFT 集成允许在 Transformers 模型上加载和训练 adapter，
而不更新全部基础参数：

- [Transformers：Parameter-efficient fine-tuning](https://huggingface.co/docs/transformers/en/peft)
- [PEFT Model API：`autocast_adapter_dtype`](https://huggingface.co/docs/peft/en/package_reference/peft_model)
- [PEFT Troubleshooting：adapter dtype](https://huggingface.co/docs/peft/en/developer_guides/troubleshooting)

本实验进一步收紧为：

- 先从精确 base revision 发现语言主干中的 `torch.nn.Linear`；
- 把完整 module name、形状、dtype 和结构 hash 写入 target lock；
- 排除 vision、connector/projector、embedding、LM output head；
- 注入后逐参数检查，只有锁定目标下的 LoRA A/B 可训练；
- 因 PEFT 的 `autocast_adapter_dtype=True` 默认会把 FP16/BF16 adapter
  提升为 FP32，本协议在创建和重载时都显式传
  `autocast_adapter_dtype=False`，并逐 tensor 证明 LoRA 为 BF16；
- 每个 seed 都从无 adapter 的干净 base 独立加载；
- Stage A 在任何正式 LoRA optimizer step 前完成；
- 保存 adapter 后必须从磁盘重新加载并复测。

“使用了 PEFT”本身不能证明这些条件成立；正式 receipt 必须保存参数审计、
target lock hash、checkpoint tree hash 和重载结果。

## 5. 服务器必须现场完成的兼容性证据

在生成正式 release signature 以前，至少保存以下机器可读证据：

1. 精确 model revision 与全部 snapshot 文件 hash；
2. Processor/chat template/preprocessor 的接口 lock；
3. 本地单图 `path` 输入产生非空视觉张量；
4. 多图按给定顺序产生视觉张量，图片数与请求一致；
5. 图片—动作交错请求可完成一次 BF16 forward/generation，并实际覆盖协议
   最大 history：8 个 action、9 张 448×448 frame；
6. hard-switch non-thinking 严格 JSON smoke；
7. hard-switch thinking 能闭合 `</think>` 并沿同一前缀输出合法有限候选；
8. 输入和 SFT target 超长时 fail closed，而不是静默截断；
9. LoRA target discovery、一次性注入和 trainable 参数审计；
10. 一次性注入进程销毁后，Stage A 从磁盘重载得到 adapter=0、
   trainable=0 的 base；
11. 实际 Python、Torch、CUDA、Transformers、PEFT、Accelerate、
    Safetensors、TorchVision 和 Pillow 版本。
12. 稳定 environment lock：依赖、Torch/CUDA/driver、BF16、GPU 能力、
    runtime 配置和 formal-offline；节点 UUID/GPU 逻辑编号只留在原始
    preflight 证据，不用于阻止能力等价节点。
13. G3/G3T/G4 backend identity：精确 model ID/revision 的 Hugging Face clean
    base，无 adapter、无 trainable 参数、无 LoRA tensor；G3/G3T 为 off，G4 为 on。

任何一项缺失时，状态应是 `BLOCKED`，不能把“模型能 import”替代为
“正式多图输入合同已通过”。

仓库内 `switchdoor_mvp.reference_adapter:build_handlers` 已把这些现场检查
接入 12 阶段流程；服务器默认应执行该实现，而不是另写一套兼容性判定。其
实际动作与允许的环境 hook 边界见 `10_REFERENCE_ADAPTER.zh.md`。这仍不代表
上述检查已经在目标服务器或真实 Qwen checkpoint 上通过。

Formal 阶段在 import 这段服务器 adapter 代码以前，会先重验 release 中的
全部 source record、当前 checkout 的执行源码以及所有 adapter/helper 的
绝对路径与 SHA-256；因此服务器兼容层必须完整纳入 freeze，不能把会改变
行为的 helper 留在签名之外。

这是面向诚实但可能出错的实验执行者的可审计链，不是针对恶意服务器操作者的
硬件/密码学远程证明。默认 Runtime 同时检查真实 backend class、模型身份和
参数树；若服务器引入自定义 Runtime，其源码审查与完整冻结仍是信任边界，
不能仅凭它在 JSON 中自报 `backend=huggingface` 就扩大结论。
