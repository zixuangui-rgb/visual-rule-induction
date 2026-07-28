# 模型、输入接口与 Processor 遥测

## 1. 冻结模型

```text
model_id: Qwen/Qwen3.5-9B
revision: c202236235762e1c871ad0ccb60c8ee5ba337b9a
precision: bfloat16
quantization: none
adapter: none
thinking: off
```

参考实现使用：

```python
AutoProcessor.from_pretrained(...)
Qwen3_5ForConditionalGeneration.from_pretrained(...)
```

模型与 Processor 使用相同 revision，`trust_remote_code=False`。加载后所有
参数 `requires_grad=False`，并拒绝 PEFT wrapper 或非空 `peft_config`。
正式运行只从名称等于该 commit SHA 的本地 snapshot 加载；若需要下载，必须
先由独立 `cache-model` 进程完成，随后正式进程在导入 Hugging Face 库前进入
offline。运行时还会核对实际浮点参数均为 BF16、无量化痕迹且全部位于指定 GPU。

## 2. 单题消息

为保持与此前 baseline 接口一致，内容顺序冻结为：

```python
[
  {"type": "text", "text": PROMPT},
  {"type": "image", "path": ABSOLUTE_PNG_PATH}
]
```

每题重新构造一条单轮消息，没有对话 history、缓存答案或跨条件上下文。

## 3. Thinking-off 不是一句自然语言要求

参考实现调用：

```python
processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
    return_dict=True,
    return_tensors="pt",
    truncation=False,
    padding="longest",
)
```

并解码最终 prompt，检查模板确实含有闭合的空 `<think>...</think>`。不会再在
prompt 中混用 `/no_think`。

## 4. 必须出现的视觉 tensor

Processor 输出必须至少包含：

- `input_ids`
- `attention_mask`
- `pixel_values`
- `image_grid_thw`
- `mm_token_type_ids`

缺任何视觉字段都属于接口失败，不能把文本-only 结果当视觉实验分数。

## 5. 每题记录什么

每个 raw prediction 保存：

- 原 PNG 宽高与 SHA-256；
- `pixel_values` shape/dtype；
- `image_grid_thw=[T,H,W]`；
- patch size 与 merge size；
- Processor 后的高宽；
- 合并后的视觉 token 数；
- `mm_token_type_ids` 中实际 image modality token 数；
- input IDs 中 image placeholder token 数（模型 config 提供 ID 时）；
- prompt/completion token 数；
- latency、峰值显存、device；
- model/processor class、依赖版本和模板 hash。

视觉 token 计算：

```text
T × H × W / merge_size²
```

正式运行不假定 448 一定是 196 token、896 一定是 784 token；这些只是当前
官方配置下的预期。必须以服务器实测值为准。如果两种分辨率得到相同 grid 或
896 token 不大于 448，本次“分辨率因子”没有真正实施，必须作为 manipulation
failure 停止，而不是解释准确率。

正式计分前会对同一语义场景的 448 与 896 各做一次不计分的真实 generation，
而不只是 Processor inspection；用于提前证明两种尺寸都能穿过完整模型链路并
记录显存。warmup 的答案对错不构成门控，也不进入分数。

## 6. Greedy 与官方推荐的区别

Qwen 的通用建议可能对非思考模式使用采样。本实验选择 greedy 是为了让同一个
输入只有一个确定输出，避免把采样方差误认为 renderer/prompt 效应。最终报告
必须注明这个边界。

## 7. 一手接口参考

- [Qwen3.5-9B official model card](https://huggingface.co/Qwen/Qwen3.5-9B)
- [Transformers Qwen3.5 model documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5)
- [Transformers multimodal chat templates](https://huggingface.co/docs/transformers/chat_templating_multimodal)
- [Transformers generation strategies](https://huggingface.co/docs/transformers/generation_strategies)
