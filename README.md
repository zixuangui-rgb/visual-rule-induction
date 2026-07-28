# Switch-Door State-Perception Factorial v1

An auditable, training-free Qwen3.5-9B experiment for selecting a single-frame
image representation and prompt before temporal hidden-rule induction.

The frozen design is a paired `2 × 2 × 2` factorial:

- native 448 vs. native 896 rendering;
- legacy vs. high-salience door rendering;
- legacy vs. operational prompt.

Selection uses 36 semantic scenes (three layouts, all twelve joint states) and
all eight conditions. A second set of 36 unseen scenes evaluates the Selection
Top-2 plus the pre-registered baseline when needed. The run contains 360–396
scored requests, no training, and no score-based stopping rule.

Read [README.zh.md](README.zh.md) and [CLAUDE.md](CLAUDE.md) for the complete
server handoff.
