# SwitchDoor J2b：冻结模型同状态四 MOVE 反事实

本实验不训练新模型。它用 128 个全新地图直接检查 J2a 的六个冻结 checkpoint
是否真正区分 `UP/DOWN/LEFT/RIGHT`，而不是从“一张 current 只配一个 MOVE”
的数据相关性猜答案。

运行顺序：

```bash
python -m switchdoor_j2b freeze
python -m switchdoor_j2b prepare-confirmation
python -m switchdoor_j2b extract \
  --source-root /path/to/vjepa2 \
  --checkpoint /path/to/vjepa2_checkpoint.pt \
  --device cpu
python -m switchdoor_j2b evaluate --device cpu
python -m switchdoor_j2b audit-final
```

路径、设备和 feature batch size 是环境适配项。数据反事实、128-root 分母、
六个固定 checkpoint、主指标和结论边界不可改变。无性能硬门。

