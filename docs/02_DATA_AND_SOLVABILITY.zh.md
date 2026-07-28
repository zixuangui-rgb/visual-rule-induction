# 数据准备、可解性与泄漏控制

## 1. 为什么不是随机生成 36 张互不相关的图

如果每张图都有不同布局，答案差异会和布局差异混在一起，模型可能靠某个位置、
墙形或颜色分布猜答案。本版使用 3 个 layout family，并在每个 layout 内完整
改变 12 个状态。这样同一布局中的反事实图只改变真正要测的状态。

## 2. Layout 生成

生成器使用固定 seed 从 7×7 网格的内部格中选择：

- 红/蓝开关；
- 红/蓝门；
- 目标；
- agent 的普通地面位置；
- 4–6 个内部墙。

所有特殊位置互不重叠，边界全部是墙。每个 split 选择 3 个布局，并要求红蓝门
及红蓝开关的左右关系在布局间至少出现两种方向。Selection 和 Confirmation
使用不同候选区间，最终规范化 layout SHA-256 必须完全不相交。

## 3. 题目为什么可解

每个最终 PNG 都经过以下独立检查：

1. agent 的黄色像素只能在红开关、蓝开关或预注册普通地面格之一出现；
2. agent 覆盖开关时，该开关至少保留规定数量和比例的精确颜色像素；
3. closed 门中心是深色竖条，open 门中心是浅色；
4. 像素 oracle 从 PNG 解码后的实际像素恢复三个字段，必须与符号标签完全一致；
5. 红门 closed↔open 时，像素差非空且全部位于红门格；
6. 蓝门同理；
7. legacy↔salient 时，像素差只能位于两扇门格。

此外，审计器会从私有符号状态调用冻结 renderer 重新绘制，并要求与最终 PNG
解码后的 RGB 逐像素完全相等；门状态使用中心区域的颜色比例和竖条证据，而不是
只看中心一个像素。每种门组合下还会重新计算 agent 覆盖前后的开关颜色比例。

这不是用生成器自己的标签“自证正确”：审计器会重新解析 PNG chunk、校验 CRC、
解压 RGB，并从最终文件反读。

## 4. 四种图片 profile

图片只依赖 resolution 与 renderer，所以每个语义场景生成 4 张 PNG：

```text
r448__legacy
r448__salient
r896__legacy
r896__salient
```

896 不是读取 448 PNG 后放大，而是直接从同一个符号 layout/state 以 128 像素
cell 原生光栅化。两种分辨率的颜色和归一化几何一致。

## 5. 公开与私有数据

```text
public/
  selection.jsonl
  confirmation.jsonl
  images/...
private/
  layouts.jsonl
  selection_labels.jsonl
  confirmation_labels.jsonl
```

模型 runner 只接收一条 public schedule 中的 image path 和 prompt。标签、
state_key、layout hash 与符号坐标只在 private。文件名与 scene/layout ID 是
SHA-256 派生的 opaque ID，不含 red/open/closed 等答案文字。

PNG 只包含 IHDR、IDAT、IEND，不写文本块、EXIF、comment 或 metadata。

## 6. Confirmation 冻结

两套数据在任何 Selection 模型调用前同时生成，`dataset_manifest.json` 和
`artifact_manifest.json` 随即写定。Selection 完成前不会构造 Confirmation
模型 schedule；只有 Selection attestation 生成后，才用冻结算法从 Top‑2 和
baseline 派生 schedule。

审计器可以读取 private 数据验证完整性，但正式 backend API 从不接收标签。

## 7. 生成结果

正式服务器每次生成后都应看到：

- Selection：36 场景、144 PNG；
- Confirmation：36 场景、144 PNG；
- 6 个不重叠 layout hash；
- Selection schedule：288 条；
- 像素 oracle：两个 split 各 144/144；
- 每个 split 的 12 个联合标签各 3 次。

`config/protocol.lock.json` 冻结了本版本预期 semantic SHA-256。PNG 压缩字节
可能受底层 zlib 版本影响，因此跨机器科学身份以符号语义与 pixel hash 为主，
每台机器仍会对自己的 PNG/artifact manifest 完整哈希。
