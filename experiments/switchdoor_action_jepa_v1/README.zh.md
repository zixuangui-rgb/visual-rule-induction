# SwitchDoor Action-JEPA v1

这是固定规则的一按钮/一门最小闭环实验：

```text
当前 RGB → Frozen V-JEPA → Action-JEPA 预测五个下一 latent → Value 选动作
                                 对照：Direct-Q 直接选动作
```

科学定义见 `EXPERIMENT_PROTOCOL.zh.md`；所有固定数字见 `config/experiment.json`；服务器执行边界见 `CLAUDE.md`。

## 参考流程

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest

python3 -m switchdoor_action_jepa generate-data
python3 -m switchdoor_action_jepa verify-data

python3 -m switchdoor_action_jepa cache-latents \
  --source-root /path/to/vjepa2 \
  --checkpoint /path/to/vjepa2.pth \
  --device cuda \
  --batch-size 64

python3 -m switchdoor_action_jepa train \
  --device cuda \
  --output-dir artifacts/checkpoints

# 训练与选择结束后，才缓存 confirmation latent 并进行最终闭环：
python3 -m switchdoor_action_jepa cache-latents \
  --source-root /path/to/vjepa2 \
  --checkpoint /path/to/vjepa2.pth \
  --device cuda \
  --batch-size 64 \
  --splits confirmation \
  --checkpoint-dir artifacts/checkpoints

python3 -m switchdoor_action_jepa confirm \
  --checkpoint-dir artifacts/checkpoints \
  --device cuda \
  --output artifacts/confirmation_report.json
```

默认 encoder factory 是包内 V-JEPA 2.1 参考 loader。服务器若需适配实际 checkout/API，可用 `--factory module:function` 替换加载实现，但必须语义等价地加载 config 注册的 source commit 与冻结 checkpoint，保持相同的 384 输入预处理和 `24×24 → 7×7` pooling，并返回有限的 `[B,49,768]`；不得训练视觉 encoder。训练/选择与 confirmation 必须使用同一个 factory。

生成器、训练器和评估器是可运行参考实现。服务器可以调整依赖、路径、设备、并行和 batch 方式，但不要改变协议中的输入、数据角色、两个正式条件、监督 target、seed、动作预算或评分单位。
