# Stage 4B 有限结果胶囊

服务器数据不能回传，因此正式沟通只使用两个机器生成的 capsule。

## Development capsule

`stage4b_development_capsule.json` 只含：

- protocol/config identity 与已验证 selection-lock SHA；
- 每个登记 predictor variant 的 eligibility、正向 initialization-seed 数、最差 seed
  delta nRMSE、最差 assignment delta 和 failure codes；
- 选中结构的 registered/stabilized、20/40、raw/EMA 完整细化摘要；
- oracle/blind direct-policy 的开发诊断摘要（只作瓶颈定位）；
- 选中的 predictor optimizer/epoch/raw-or-EMA 与 readout；
- no-eligible fallback 是否触发；
- 明确的 `development_only=true` 与 `fresh_confirmation_used=false`。

这些数字只解释为什么锁定该候选，不能作为正式性能结论。

## Confirmation capsule

`stage4b_confirmation_capsule.json` 必须包含：

- selection lock、freeze 和 execution 的 SHA identity；
- fresh L3 roots、初始化/readout seeds 和四类 raw record 的 expected/observed 分母；
- predictor/readout model-output failure counts 与 scientific deviation count；
- selected/reference oracle/blind mean accuracy；
- primary difference-in-differences、crossed root-seed CI、正向 initialization/order/readout
  seed 数及 min/median/max；
- selected oracle−blind、real-next ceiling、oracle/ceiling；
- informative absolute/rule-delta nRMSE gain、decoder-free assignment gain、neutral ratio、state/action
  assignment；
- privileged nearest-successor accuracy，T/O/B × V0/V* 的 gold-MOVE、false-INTERACT
  与两个 margin，以及 readout-interface decomposition；
- 每条资格布尔量、唯一 result state 和 claim boundary。

Capsule 不含 root/frame ID、逐 cell/seed 数组、服务器路径、原始日志、bootstrap draws 或
模型文件。接收端没有 raw 数据时，只能声明“服务器内部 scorer 已完成绑定检查”，不能
声称本地独立重放。

## Result state 解释

- `INVALID_EXECUTION_CONTRACT`：缺行、重复、泄漏、绑定失败或科学偏差；不能解释模型。
- `INDETERMINATE_READOUT_BOTTLENECK`：真实 successor readout 仍不足，动作桥接不可判。
- `ACTION_GAIN_WITHOUT_PREDICTOR_MECHANISM`：动作变好但 latent 机制证据不支持 JEPA 因果解释。
- `UNSTABLE_UPGRADE`：平均正向且机制成立，但 CI 或 fresh seeds 稳定性不足。
- `PREDICTOR_POSITIVE_BRIDGE_NOT_FIXED`：规则 predictor 已改善，但 readout/interface 没有充分转成动作。
- `QUALIFIED_STABLE_RULE_JEPA_PIPELINE`：全部登记资格条件满足。
- `VALID_NO_STABLE_UPGRADE`：有效执行，但没有建立稳定升级；不等于证明候选等价。
