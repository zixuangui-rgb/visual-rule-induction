# Official implementation references

Only first-party model/library documentation is used for the runtime interface:

1. [Qwen/Qwen3.5-9B model card](https://huggingface.co/Qwen/Qwen3.5-9B)
2. [Transformers Qwen3.5 documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5)
3. [Transformers multimodal chat templates](https://huggingface.co/docs/transformers/chat_templating_multimodal)
4. [Transformers generation strategies](https://huggingface.co/docs/transformers/generation_strategies)
5. [Qwen3.5 configuration at frozen revision c202236](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json)
6. [Qwen3.5 preprocessor configuration at frozen revision c202236](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/preprocessor_config.json)

Server Claude Code must still verify the exact installed API against the frozen
model revision. Documentation pages may describe newer Transformers releases;
they are evidence for the intended interface, not permission to silently change
the scientific protocol.
