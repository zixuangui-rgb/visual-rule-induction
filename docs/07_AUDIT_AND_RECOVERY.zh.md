# 审计、不变量与恢复

## 1. 数据不变量

- 两个 split 各 3 layout、36 scene、144 image；
- 每个 layout 有完整 12 状态，各一次；
- 两个 split layout hash 无交集；
- none agent 不在开关、门、墙或目标上；
- 红蓝门/开关不绑定固定左右方向；
- 每张图片像素 oracle 正确；
- 每张最终 PNG 与冻结 renderer 逐像素一致，门状态由区域证据而非单像素判定；
- 开关被覆盖仍有可见颜色；
- 门翻转只改对应门格；
- renderer 只改门格；
- PNG 无 metadata；
- public 无 target/state 泄漏。

## 2. 调度不变量

- Selection 恰好 288 个唯一 request ID；
- 每个 scene 恰好 8 个条件；
- 每个条件在各 block position 的次数最多差 1；
- request 绑定 image SHA、prompt SHA、模型和 generation contract；
- 审计器用冻结 seed、算法和锁定的私有 scene 顺序重建 Selection schedule，
  要求逐行完全相同；
- Confirmation 只有 Selection attestation 后才能派生；
- Confirmation 是 72 或 108 个请求。

## 3. 模型不变量

- 固定 model/revision；
- BF16，无量化、无 PEFT；
- 所有参数冻结；
- thinking-off；
- 单图确实产生 pixel_values 和 grid；
- 448/896 Processor grid 不同；
- greedy、fresh context、零语义 retry。

## 4. 输出不变量

- 一条 schedule 必须有且只有一个 raw 文件；
- 缺输出是基础设施错误，不静默缩分母；
- invalid 是模型结果，计错但不阻断；
- raw output 和 request input 均有 SHA-256；
- 每个 raw 绑定同一 runtime fingerprint；该指纹包含模型快照全部文件的
  内容清单摘要，因此换权重、软件栈、GPU 或 attention backend 后不能混合恢复；
- scores 可从 predictions 与 private labels 重算；
- Selection attestation 绑定数据、schedule、predictions 与排名；
- Confirmation 结果不反馈修改候选。

## 5. 恢复原则

每个 raw request 文件使用临时文件 + fsync + atomic rename 写入。再次执行时，
若文件存在就验证并复用；不覆盖。聚合 JSONL、scores、attestation 和 report
也使用“存在则必须完全相同”的策略。

`preflight.json` 已存在时不会再次执行两次 warmup，而是核对数据与 runtime
fingerprint 后复用原证据，避免可变 latency/显存使合法 resume 失败。run 根
有单进程独占锁，不支持多个 GPU 进程共享写入。

一个无法完全消除的边界是：进程可能在 GPU 已完成生成、raw 文件尚未原子提交
之间崩溃。重启后该 request 会再调用一次。由于 greedy 理论上确定，但底层
数值仍可能受环境影响，最终必须披露这种 crash ambiguity；不要谎称绝对只有
一次底层调用。

## 6. 审查命令

```bash
python3 -m compileall -q src tests scripts
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 scripts/verify_package.py --require-clean
```

服务器完成后再运行：

```bash
PYTHONPATH=src "$PYTHON_BIN" -m switchdoor_state_eval \
  audit --prepared /absolute/prepared/path

PYTHONPATH=src "$PYTHON_BIN" -m switchdoor_state_eval \
  report --run /absolute/run/path
```
