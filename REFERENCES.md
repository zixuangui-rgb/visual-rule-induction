# Implementation references

The experiment is self-contained; these sources justify the model-facing
implementation choices and are not runtime dependencies.

- [Qwen3.5-9B model card](https://huggingface.co/Qwen/Qwen3.5-9B)
- [Transformers Qwen3.5 documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5)
- [Transformers multimodal chat templates](https://huggingface.co/docs/transformers/chat_templating_multimodal)
- [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer)
- [PEFT LoRA configuration](https://huggingface.co/docs/peft/en/package_reference/lora)
- [Transformers PEFT integration](https://huggingface.co/docs/transformers/en/peft)

The official documentation supports interleaved image/text inputs through a
processor, prompt-completion SFT with completion-only loss, VLM datasets with an
`images` list, and PEFT LoRA target-module selection. The reference code keeps
these interfaces behind adaptation points because exact library APIs may change.
