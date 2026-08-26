# 服务器 Claude Code 交接

先完整阅读 `EXPERIMENT_PROTOCOL.zh.md` 与 `config/experiment.json`。本任务只交付一个
rule-blind predictor 结构参照数，不扩展成完整 rule-conditioned 实验。

## 执行顺序

1. 在服务器已有实验目录中寻找 raw data、latent cache、checkpoint、prediction tensor 和
   receipts；先按协议 compatibility key 分类，不按文件名或汇总表猜身份。
2. 若存在完全兼容的 `rule_blind` confirmation prediction tensor，写一个最薄 adapter 生成
   本包 NPZ 和 `source_receipt.json`，随后只运行 canonicalize、score、render，不重新训练
   或推理。
3. 若没有已冻结、可绑定的 blind predictor，不要临时选择模型或 recipe；先在独立完整协议中
   冻结实际 predictor，再回到本包。理论 50% 不能冒充服务器实测结果。
4. 不要把旧 J2h、R1、简化 `Consequence` 或固定模板 D4 的分数混入。
5. 保留内部 source/data/model receipt、runtime ledger、raw tensor、canonical rows、root values、
   bootstrap 和 canonical score。最后只传回 `RULE_BLIND_PREDICTOR_BASELINE.md`。

## compatibility key

至少逐项核对：

```text
protocol/schema
mechanism family and door response
split and exact root/pair grid
public observation and action horizon
encoder/checkpoint/preprocess/latent shape/dtype
predictor architecture/training recipe/model seeds and actual file identities
arm identity and zero rule channel
target definition/distance/metric/root aggregation
fixed denominator and confirmation exposure status
```

任一科学项不同就不能直接复用分数。可以复用兼容的底层图像或 latent cache，也可以编写
adapter 后重新复算；不得 pool 不同协议的 rows。

## 科学固定项

- 唯一 arm、allowed/forbidden inputs 和零 rule channel；
- 128 roots、每 root 6 pairs、两个 endpoints、3 seeds 的完整网格；
- pair identity、target 互换、模型失败留在分母；
- pair 两端复用一次 blind inference 的 prediction 与 status；
- 逐元素 latent MSE、严格 `<`、tie 记错和 root-first 聚合；
- 唯一回传字段及四位百分比格式；
- 不使用 confirmation 做训练、选择或调参。

## 工程自由度

服务器可适配 Python/CUDA/PyTorch、路径、缓存、GPU 拓扑、batch 实现、混合精度、容器、
调度、分片和断点恢复。适配不得改变有效 batch/更新 recipe、模型输入输出、tensor identity、
row 网格或评分。若数值后端导致 paired blind prediction 超过注册容差，统一 pair batching 或
确定性 eval 后重跑同一请求；不能放宽指标以接受结果。

## 回传纪律

`render` 会重读原始 NPZ 与 receipt、重算 canonical score，再生成一行 Markdown。不要手填、
添加解释、表格、路径、
区间或第二个指标。若有效性检查未通过，不得生成一个看似正式的数字，应先修复同一协议下
的工程问题；无法修复则明确报告阻塞，而不是伪造 baseline。
