# Stage 6: Continuous Belief–JEPA Correction

This package evaluates one frozen, physically continuous SwitchDoor loop:

```text
first informative real INTERACT transition
→ append to the full factual event ledger
→ frozen Qwen Reader sees at most three trailing same-level events ending there
→ strict parser + evidence verifier
→ closed two-rule belief update
→ frozen Stage 4B P0/V2 Action-JEPA
→ one real action → observe → update → replan
```

There is no training in this stage. The primary paired contrast asks whether applying the verified
Reader update to the multi-hypothesis controller reduces full-episode penalized action cost relative
to blocking the same update. Raw server artifacts remain on the server; only the scorer-generated,
bounded capsule may be returned.

Each non-oracle trajectory has exactly one registered acquisition opportunity: its first informative
real INTERACT. The full append-only ledger remains available for provenance, while the frozen Reader
prompt is a preregistered window of at most three trailing same-level events ending in that transition.
This matches the shortest Stage 5 bridge shape and stays inside the inherited 1024-token contract
without runtime truncation or history-dependent retries.

Stage 6 newly deploys the Stage 4B-frozen JEPA beyond its switch-position qualification cells to
fresh route forks. A negative composite result is therefore not componentwise attribution, and the
root-first interval applies only to the registered 64 composite roots, not an L2/L3 superpopulation.

The authoritative human protocol is [EXPERIMENT_PROTOCOL.zh.md](EXPERIMENT_PROTOCOL.zh.md). See
[README.zh.md](README.zh.md) for the execution overview, [CLAUDE.md](CLAUDE.md) for the server-agent
handoff, and [RESULT_CAPSULE.zh.md](RESULT_CAPSULE.zh.md) for the return boundary.

All machine-enforced scientific constants come only from `config/experiment.json`.
