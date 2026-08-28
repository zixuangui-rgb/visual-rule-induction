# Stage 3 有限回传 Capsule 合同

服务器原始数据不能回传，因此正式 scorer 只导出一个不含样本级数据的 canonical JSON：
`stage3_decision_capsule.json`。其内容直接来自 freeze、execution receipt 和正式 score，不能接受人工输入
estimate、CI 或诊断数值。

## 必须包含

- evidence scope：raw 留服务器、服务器内部 deep replay、本地未独立 replay；
- identity：protocol、事前 run nonce、binding、source revision、config/implementation、root/schedule、
  三个 checkpoint SHA；
- integrity：score、execution receipt 和 essential artifact manifest SHA；
- 全部 validity checks，科学 deviation 必须为空；
- expected/observed 固定分母与保留的 model-failure rows；
- 主差 estimate、95% CI、`n=32 roots`、bootstrap draws/seed；
- 两 arm 的 root-mean cost、完成数和 normalized 次指标；
- active probe/singleton、reactive wrong/recovery 的完整机制计数；
- predictor invalid、fallback、action cap、episode failure 等技术诊断；
- mapping、initial commit、model seed 三组完整预注册 subgroup；
- 固定 interpretation、支持规则和 claim boundary。

## 禁止包含

- root ID、逐样本/逐动作记录、RGB、prompt/model raw output；
- 服务器绝对路径、机器名、stack trace、scheduler log；
- checkpoint 内容、缓存、依赖全树 hash；
- 未预注册 subgroup 或人工挑选的 cells；
- “本地独立复算通过”之类超出证据等级的措辞。

## 生成与完整性

- 使用 sorted-key、无空格 canonical JSON、禁止 NaN/Inf、末尾单换行；
- 文件名固定；相同内容可幂等复用，不同内容禁止覆盖；
- 一个事前 nonce 只绑定一个 freeze/output；
- capsule 大小不超过配置的传输 envelope；这只是回传合同，不是性能有效性门；
- 同时转达 capsule SHA，只用于防止错传和工件错配，不把它描述成第三方密码学证明。

缺失/重复 cell、binding/hash 不一致、raw replay 失败、prediction 污染事实、private 泄漏、分析方向或
独立单位改变、科学 deviation 非空、既有 capsule 内容不同，均不得生成 `STAGE3_SCORED` capsule。

零效应、负效应、CI 跨零、predictor invalid/no-plan、fallback、action cap 和 episode failure仍可生成
完整 scored capsule；它们是结果，不是有效性失败。基础设施未完成时只报告
`INFRASTRUCTURE_INCOMPLETE`，补齐同一 binding 后再评分。
