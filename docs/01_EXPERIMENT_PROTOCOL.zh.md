# 冻结实验协议

## 1. 因子矩阵

本实验采用完整 `2×2×2` 因子设计：

| 因子 | 低/基线水平 | 高/修订水平 |
|---|---|---|
| resolution | 448 | 896 |
| renderer | legacy | salient |
| prompt | legacy | operational |

共 8 个条件。所有条件使用同一模型、同一 revision、同一组语义场景、同一输出
schema 和同一 greedy 解码。每个语义场景在 8 个条件下重复出现，因此条件比较
是配对的；但 8 次调用不是 8 个独立场景。

## 2. 数据单位

每个 split 有 3 个 layout family。每个 layout 固定墙、门、开关、目标和一个
普通地面位置，然后生成完整笛卡尔积：

```text
agent_on_switch ∈ {red, blue, none}
red_door       ∈ {closed, open}
blue_door      ∈ {closed, open}
```

所以每个 layout 有 `3×2×2=12` 个状态，每个 split 有 36 个语义场景。12 个
联合标签在每个 split 中各出现 3 次；每个 agent 类 12 次；每扇门开/关各
18 次。

独立环境单位是 layout family，只有 3 个，不是 36 张图或 288 次调用。报告
只做描述性工程验证，不做强显著性主张。

## 3. 两阶段流程

### Selection

36 个场景 × 8 个条件 = 288 次。必须全部完成后才评分和排名。

排名顺序冻结为：

1. 三字段 full exact count，越高越好；
2. 两扇门 joint exact count；
3. 三个字段中最差的 correct count；
4. 两扇门 strict counterfactual pair count；
5. 实际平均视觉 token，越少越好；
6. prompt UTF-8 字节数，越少越好；
7. condition ID 字典序，仅作为确定性最终 tie-break。

### Confirmation

Selection Top‑2 冻结后，才生成 Confirmation 运行 schedule。数据本身已经在
Selection 前生成并哈希。运行条件是：

- Top‑2；
- 如果 Top‑2 不含固定 baseline `r448__legacy__legacy`，再加入 baseline。

因此是 2 或 3 个不重复条件、72 或 108 次；不会重复跑 baseline 来制造伪
重复。Confirmation 表现差时不替换条件、不补选、不改 prompt。

## 4. 随机化与阻断

语义场景是 block。同一 block 内的条件顺序采用预注册 seed 和循环平衡排列；
block 顺序另行打乱。Selection 中每个条件在 8 个位置上的出现次数最多相差
1。Confirmation 对 2/3 个条件同样平衡。

参考执行器固定为单进程、单张 H800 串行运行，并对 run 目录持有独占锁，避免
设备与条件混淆以及多进程覆盖 raw 文件。本轮不要直接用 4 个进程共享同一输出
目录；若以后确需多卡，须另行预注册互斥 shard 与确定性合并方案。

## 5. 解码

- `enable_thinking=False`
- `do_sample=False`
- `num_beams=1`
- `max_new_tokens=96`
- 不传 temperature/top-p/top-k
- 每题全新单轮上下文
- 自由生成后严格 JSON 评分
- 解析失败固定分母计错
- 零语义 retry

选择 greedy 是为了去掉采样噪声、干净比较输入组合。它不是 Qwen 官方为通用
非思考任务推荐的唯一最优设置，因此结论必须写成“本协议下”的表现。

## 6. 不使用准确率硬门

`config/protocol.json.execution.accuracy_or_parse_thresholds` 必须为空，
`stop_on_low_model_score` 必须为 false。低分、恒猜和 invalid 都是需要完整
记录的实验结果。
