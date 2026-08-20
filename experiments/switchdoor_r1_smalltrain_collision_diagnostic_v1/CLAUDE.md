# 服务器执行 Agent 说明

开始前依次阅读 `README.zh.md`、`EXPERIMENT_PROTOCOL.zh.md` 与
`config/experiment.json`。本包是一个 train-only failure-localization diagnostic，不是允许
临场调参的开发实验。

## 不可改变的科学项

- 父 R1 commit、scientific-config SHA、正式触发状态、train FeatureStore、三组 Predictor
  来源和 train-only neutral tau 的身份绑定；
- 禁止读取父 validation/confirmation tensor 或逐 row 结果用于 selector、collision、训练、
  阈值或解释；
- 32-root 每 stratum 一个、16-root 为固定 checkerboard 嵌套子集；selector 不能读取 target、
  feature 或模型分数；
- 30 个 correct-rule jobs：2 tiers×3 lineages×5 seeds；16/32 配对初始化但独立 fresh train，
  禁止 warm-start、挑 seed、重启或替换；
- 原 4384-param Adapter、公开输入、parent loss、AdamW recipe 与 2048 fixed updates；每步
  必须等价于完整 16/32-root panel 的 root-first mean；
- 两 tiers 与全部 jobs 无条件完成；固定 final 主判定，不 early-stop、不选中间 milestone、
  不追加预算；
- run pass 必须逐 strict pair 双向全对且所有 neutral pair/base 全过；total loss、平均分与
  decoder effect 不能替代；
- exact audit 扫全 4096 parent train roots，并使用真实 tensor/effective BYPASS key；
- 固定分母、聚合规则、状态优先级和 claim boundary。

改变以上任一项必须登记新协议，不能继续使用 R1D v1 名称。

## 可以按服务器现实适配

- 父包、FeatureStore、checkpoint、输出和缓存的绝对路径；
- Python/CUDA/PyTorch 的兼容版本和 checkpoint loader 包装；
- 单卡、多卡、Slurm、容器和 worker 数；
- micro-batch 与 gradient accumulation，只要一个 optimizer step 的最终梯度仍严格对应
  该 tier 完整 roots 的等权 root-first estimator；
- 不改变 tensor dtype/语义、数值预算或评分结果的性能优化；
- near-collision sensitivity 因成本或 scale 缺失而不执行，但必须明确输出
  `descriptive_near_collision_unavailable`，不能静默省略。

Git clean、GPU 型号、缓存目录名称和启动器不是科学硬门。所有实际适配写入 runtime
receipt。

## 固定执行顺序

1. 校验本包 config，并绑定父 commit/config/result report/train FeatureStore/source/tau；
2. 强制证明运行没有加载 validation/confirmation FeatureStore；
3. 生成 selection manifest，验证顺序不变性、32 一 stratum 一 root、16⊂32 与计数平衡；
4. 扫描父 train 全部 4096 roots 的 exact effective-input collisions，保留完整冲突组与
   concordant duplicate multiplicity；
5. 无条件收齐 train16 的 15 个 fixed terminal outcomes；
6. 无条件收齐 train32 的 15 个 fixed terminal outcomes；
7. 冻结恰好 30 个 complete-or-registered-failure terminal outcomes；
8. 对每个 final checkpoint 生成逐 factor/root/context/pair/direction 与 neutral 原始行；
9. 可选运行 32-root near sensitivity，或保存明确 unavailable 状态；
10. 聚合全部 30 jobs 与 collision 轴，按机器配置的优先级产生唯一 primary state；
11. 保存环境、协议偏差和所有 raw/report SHA。任何 exact collision 或早期低分都不得跳过
    后续注册 job。

## 数值失败与环境错误

注册的 prediction/loss/gradient/parameter non-finite 是诊断结果：保存最后有限 Adapter、
failure update 和 receipt，final run pass 固定为 false，禁止重跑。文件缺失、父 identity
错误、selector/scorer/分母变化或读取了禁用 split 属于 `invalid`，不能伪装成数值失败。

## 完成与交付

本地单测、compile 或 synthetic smoke 只证明参考实现。服务器完成必须包含：父绑定、nested
panel manifest、all-train exact audit、30 个 terminal outcomes、完整曲线、逐 pair/root
评估、机器 final report 和 runtime receipt。性能为负也必须完整交付。

最终说明必须把观察与解释分开：没有 exact collision 不等于 public state 充分；tiny-panel
fit 不等于泛化；decoder effect 不得反写 latent memorization；本包永远不授权 Reader、
planner 或闭环集成。
