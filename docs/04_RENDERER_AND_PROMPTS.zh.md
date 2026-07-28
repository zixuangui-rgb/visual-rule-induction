# Renderer 与 Prompt 具体定义

## 1. 共同元素

- 7×7 网格；
- 深灰墙、浅色地板、绿色目标；
- 红/蓝圆形开关；
- 黄色菱形 agent，深色描边；
- agent 在开关上时开关仍形成彩色 halo；
- 所有图片无文字、箭头、OPEN/CLOSED 图标或答案性 overlay。

## 2. Legacy renderer

它保留此前修复遮挡后的画法：

- closed：门格内缩 7 像素，实心门色，三条 5 像素深色竖条；
- open：门格内缩 7 像素，7 像素彩色边框，中心为近白色
  `[250,250,247]`；
- 该近白色与普通 floor `[246,246,240]` 不完全相同。

## 3. Salient renderer

只强化门的视觉定义，其他元素不变：

- closed：内缩 3 像素，门色面积更大，三条 7 像素深色竖条；
- open：内缩 3 像素，10 像素粗彩色边框；
- open 中心精确使用普通 floor 色。

代码会验证 legacy/salient 的所有像素差只落在红/蓝门格，不允许顺带改变开关、
agent、墙或布局。

## 4. Legacy prompt

`prompts/legacy.txt` 是此前单帧校准 prompt 的原文，其中含一条具体 JSON
syntax example。保留它是为了形成真实 baseline；它也可能造成默认答案偏置，
所以报告需观察预测分布。

## 5. Operational prompt

`prompts/operational.txt` 明确要求：

1. 先看 agent 下方 halo；
2. 单独看红门中心；
3. 单独看蓝门中心；
4. closed 是实心门色加深色竖条；
5. open 是彩框加非红/蓝的浅色中心；
6. 不推断隐藏规则，只报告当前画面。

它不含任何填好值的 JSON 例子，避免具体答案成为默认模板。

## 6. 为什么不是 “A door with a colored frame and clear center is open.”

这句话方向正确，但 “clear” 容易被理解成透明、空洞或玻璃，而且没有告诉模型
究竟检查门的哪个部位。本版改成可操作定义：看门中心是否被门色填满、是否有
深色竖条；open 中心是浅色且不被红/蓝填满。
