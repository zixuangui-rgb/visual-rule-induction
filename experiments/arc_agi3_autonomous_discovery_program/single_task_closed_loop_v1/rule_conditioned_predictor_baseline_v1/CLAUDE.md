# 服务器 Claude Code 交接

先完整阅读 `EXPERIMENT_PROTOCOL.zh.md`。本任务是从冻结数据/checkpoint 做现场测量，不是重放
既有分数。

## 执行

1. 定位 J2b 与 J2h 的源实验根目录，核对冻结配置、confirmation 数据、固定 seed/lineage、
   root 集与 checkpoint 身份。
2. 不读取历史 `results`/evaluation JSON、`confirmation_summary`、报告或其中的分数。若有严格
   来源绑定的底层 raw prediction tensor，可按协议把它作为缓存；否则真实加载 checkpoint 前向。
3. 运行：

```bash
python3 -m switchdoor_predictor_baselines measure \
  --j2b-root <J2b源实验根目录> \
  --j2h-root <J2h源实验根目录> \
  --device <服务器设备> \
  --batch-size <批大小> \
  --result-json artifacts/fresh_measurement.json \
  --output PREDICTOR_STANDARD_BASELINES.md
```

4. 检查内部 JSON 状态与计数；最终只传回 `PREDICTOR_STANDARD_BASELINES.md`。

## 不可改变

- J2b：三个固定 seed、128 roots、collapsed action、strict nearest、root-first 聚合；
- J2h：三个固定 RR lineage、128 roots；每个 lineage 使用自己注册的 repair checkpoint，且该
  lineage 的两步共用它；两步 `history=False`，masked 第一步真实 `Q1hat` 输入第二步、strict
  pass/block、root-first 聚合；
- 固定分母包含模型输出失败；禁止用 ground-truth Q1 修复第二步输入；
- 禁止硬编码、抄录、读取或校准到任何历史/预期分数；
- `--result-json` 与 `--output` 必须是不同的新输出路径，且不得覆盖源数据或 checkpoint；
- 最终 Markdown 只能有协议规定的两个字段。

## 可以适配

可根据服务器现实调整源根目录内的路径解析、依赖、缓存、device、GPU 拓扑、batch size 和启动
方式，并把适配记录在内部 JSON。不得为适配环境而改变数据、checkpoint、模型输入、评分或聚合。

无法验证任一科学身份或完成固定分母时，报告具体缺失项，不生成正式 Markdown。
