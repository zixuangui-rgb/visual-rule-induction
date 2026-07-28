# 结果阅读模板

正式 `report.md` 由代码自动生成。人工总结至少回答：

## 1. 数据与运行是否有效

- 数据审计是否 PASS；
- Selection/Confirmation 调用是否分别为 288 和 72/108；
- 448/896 `image_grid_thw` 与视觉 token 是否实际不同；
- 是否有缺失、retry、OOM、环境偏差；
- thinking-off、模型 revision 与无 LoRA 是否有证据。

## 2. Selection 观察

- 8 个条件完整表；
- 是否存在恒猜、invalid、agent/门偏科；
- 哪个因子主效应最大；
- renderer 与 prompt 是否有交互；
- Top‑1/Top‑2 差几题；
- 三个 layout 是否方向一致。

## 3. Confirmation 观察

- Top‑2 和 baseline 的新布局分数；
- 每个候选相对 baseline 的逐 layout 差；
- 反事实 strict pair 是否改善；
- Selection 优势是否在新布局消失；
- 结论属于 advantage / unresolved / no improvement 中哪类。

## 4. 对个人后续工作的含义

- 若一个输入组合明显更稳：冻结它，进入 before/action/after 动态变化读取；
- 若 prompt 有效而 renderer 无效：优先改善任务说明，不必立即换视觉 encoder；
- 若 renderer 有效：后续 history 全部统一新画法，避免输入定义漂移；
- 若 896 无收益：后续节省视觉 token；
- 若所有条件都差：再单独审批 crop、多视图、专门视觉 encoder 或 JEPA；
- 不要从本实验直接跳到“LoRA/JEPA 有效或无效”。
