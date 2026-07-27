# Visual Rule Induction

Auditable experiments for inferring executable hidden world rules from visual
interaction histories.

The active v3 experiment uses the exact frozen
`Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a` checkpoint. It first
compares frozen hard-switch thinking-on and thinking-off inference on paired
inputs, then tests language-side LoRA strictly in non-thinking mode. The LoRA
effect is always measured against the frozen non-thinking baseline.
The complete active protocol ID is
`qwen35-9b-switchdoor-rgb-lora-thinking-ablation-v3`.

Both frozen modes run all six final conditions, and both predicted rules are
scored on fixed-executor private probes. Qwen rule-use model calls run only for
frozen thinking-off and the three non-thinking LoRA seeds; frozen thinking-on
does not run a second rule-use thinking factor.

This repository currently contains the complete protocol, deterministic data
generator, evaluation controls, reference server adapter, tests, and handoff
documentation, including a sanitized in-repository decision record, the
historical v2 solvability remediation, and the active v3 thinking ablation.
Thinking-on uses bounded reasoning followed by tokenizer-exact finite-choice
answer decoding. Both frozen modes use deterministic greedy decoding, so claims
are limited to this hard-switch, fixed-decoder comparison rather than Qwen's
best possible sampled performance.

Raw meeting notes and earlier planning files are not runtime dependencies. The
directory name still contains `2b` and `v1` for historical continuity; it does
not identify the active protocol. All v1 data/results are invalid, and v2
artifacts cannot be reused as v3 formal evidence.

Prepared datasets still use the `switchdoor-v2-*` data-artifact schema prefix.
That prefix is not the protocol version and does not authorize reuse of a
historical v2 release.

The active v3 checkout passes 199/199 local no-model tests, including E2E
coverage of the complete 12-stage fake-runtime route. This
validates the local contracts and plumbing only; no real 9B checkpoint, H800
inference, or LoRA result has been produced in this checkout.

For the complete Chinese documentation, see
[README.zh.md](README.zh.md).

For the server-side Claude Code entrypoint and byte-for-byte package check, see
[handoff/README.zh.md](handoff/README.zh.md) and run:

```bash
python3 scripts/verify_handoff.py --require-clean
```
