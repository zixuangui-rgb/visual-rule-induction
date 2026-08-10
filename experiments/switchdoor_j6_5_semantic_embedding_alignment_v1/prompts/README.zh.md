# Prompt 来源

正式 alignment/rule prompt 只使用共享 core
`switchdoor_j6_method_core.prompts.prompt_contract()`；其 identity 由 core 写入
scientific bindings。`semantic_atom_target.txt` 只定义 J6.5 的冻结语义辅助
target，不会作为模型可见的 alignment/rule prompt。
