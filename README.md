# Visual Rule Induction

Auditable experiments for inferring executable hidden world rules from visual
interaction histories.

The first experiment tests whether a frozen `Qwen/Qwen3.5-2B` model can recover
two hidden Switch-Door rule parameters from action-aligned RGB histories, and
whether language-side LoRA improves held-out performance without training the
vision path.

This repository currently contains the complete protocol, deterministic data
generator, evaluation controls, reference server adapter, tests, and handoff
documentation, including a sanitized in-repository decision record. Raw meeting
notes and earlier planning files are not runtime dependencies. Local no-model
validation is complete; real Qwen, CUDA/H800, and LoRA execution must still pass
the documented server-side gates.

For the complete Chinese documentation, see
[README.zh.md](README.zh.md).
