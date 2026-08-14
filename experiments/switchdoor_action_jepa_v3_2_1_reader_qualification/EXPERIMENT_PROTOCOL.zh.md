# SwitchDoor Action-JEPA V3.2.1：WIN-frame Reader 资格实验

固定数字、枚举、模型身份、训练预算和判定阈值只以
`config/experiment.json` 为准。

## 唯一研究问题

在冻结视觉编码器和下游控制器后，一个预先固定训练预算的受监督 reader，能否从
一次真实、事实 `WIN` 事件的后继画面中稳定读出绿色或蓝色目标 bit，并在新布局上
恢复冻结控制器的大部分 oracle 可用空间？

完整链路是：

```text
L1 最后一个事实 WIN 的真实后继 RGB
  -> 冻结 V-JEPA tokens
  -> 候选 Reader 的两个目标 logits
  -> softmax belief
  -> 冻结 Predictor + DualTargetValue
  -> L2 闭环控制
```

旧 V3.2 已经是正式负结果。它的 learned、uniform、opposite 和 donor 行为几乎相同，
方向翻转机制也未出现；与此同时，oracle 与 uniform 之间仍有明显控制空间。该结果
把瓶颈定位到 WIN 画面的 belief 读取接口，但不能区分训练不足、reader 过重和空间
池化损失。旧结果在本包中只作开发诊断，不能充当新的 confirmation。

本轮不训练新的 Predictor 或 Value，不增加历史、探索、LLM、搜索或测试时学习。

## Fresh 数据与信息边界

每个 base-game root 含一个 support 布局和一个 query 布局，并产生绿色正确和蓝色
正确两个孪生 game。孪生 game 共享布局、物理动力学和事实反馈前的 RGB；目标颜色
只决定进入哪个可见目标时返回 `WIN`。

reader 的唯一正式输入是 L1 最后一个事实 `WIN` 事件的真实后继画面经冻结 V-JEPA
得到的 tokens。标签只在 trainer 内由事实 `WIN` 对应目标确定。reader 看不到规则
文字、坐标、图回报、oracle 路线、root/split/twin/donor identity 或 query 结果。
预测画面不能作为 reader evidence。

训练、selection、confirmation 以完整 base-game root 隔离。一个 root 的两个布局、
两个目标孪生和全部 D4 等价布局必须留在同一 split。生成器必须确定性重放并排除
配置列出的全部前序实验 layout bank。旧 V3.2 的所有 split 都已成为开发信息，不能
与本轮 fresh split 重合。

独立统计单位始终是 base-game root。目标孪生、训练 seed、episode、level 和动作
都只是 root 内重复，不得冒充独立样本。

## 冻结编码与三条 reader 臂

同一个冻结 V-JEPA forward 同时保留原生 patch tokens 和空间池化 tokens。预处理、
checkpoint 与模型身份在所有臂中完全相同。继承的 Predictor 和 DualTargetValue
始终只使用原有池化特征合同。

正式候选臂只有：

- `t7_repaired`：复用 V3.2 的 Transformer + attention-pool BeliefHead 架构，只修复
  数据规模、配对采样和优化预算；
- `l7`：共享 token 投影与 content-attention pooling 的轻量 reader，读取池化 tokens；
- `l24`：与 `l7` 完全相同的 reader、参数和训练合同，只改为读取原生 tokens。

所有 reader 都输出按绿色、蓝色排序的两个 logits。`l7` 与 `l24` 不使用绝对位置
embedding，因此二者的唯一科学变化是输入 token 网格。旧 DualTargetValue 直接读取
WIN latent 的结果可以报告为零训练诊断，但不属于候选臂，也不能事后替代 selection
winner。

本包还注册三项仅用于定位的旧 V3.2 诊断：读取旧 checkpoint 的混淆、logit 与孪生
排序统计；在少量完整 twin roots 上做固定预算的过拟合检查；以及从随机初始化延长
旧 T7 训练并在注册 step 保存快照。它们只使用 train 或旧 selection，不产生正式
checkpoint，不参与新 reader selection 或 qualification。具体预算只读配置。

## 配对训练合同

每个 minibatch 先抽取互不重复的 root，再把每个 root 的绿色和蓝色 WIN frame 同时
放入 batch。一个 epoch 内完整、无放回地覆盖所有训练 root；root 顺序和 pair 内颜色
顺序均由固定 seed 打乱。这样每次梯度更新都在匹配布局内比较两种目标，避免背景
布局噪声主导小信号。

三臂共享相同的数据顺序、交叉熵目标、优化器合同、固定训练预算和注册 seed。
不加入 pairwise 辅助损失，不选最好 epoch 或最好 seed，不 early-stop；正式 checkpoint
始终是注册末 epoch。selection 曲线只作诊断，不能改变预算。

V-JEPA、外部 Predictor、DualTargetValue 和 residual scale 全程冻结。reader 梯度
不得流入任何冻结组件，各 reader 之间不得共享可训练参数。

## Selection 与 Confirmation 隔离

三臂在 selection 上按配置定义的 root-mean classification cross-entropy 排序。先在
每个 root 内平均两个孪生和全部注册训练 seed，再平均 roots。数值最低者是唯一
winner；只有数值完全相同才使用配置中的确定性优先级。selection 不使用闭环表现，
也不能查看 confirmation。

所有 reader checkpoint 与 winner receipt 冻结后，才允许打开 confirmation：

- 三臂都运行直接 WIN-frame 分类，结果只作描述，不能重新选择 winner；
- 只有预先冻结的 winner 运行完整闭环、belief 干预和 oracle 诊断；
- 看过 confirmation 后不得改 reader、阈值、温度、预算或 checkpoint 再评分。

低分、恒猜、某 seed 失败或 confirmation 排名与 selection 不同都是有效结果，不能
删除或重跑选择性样本。

## Winner 的闭环干预

winner 的 logits 经 softmax 形成 belief，再与冻结 DualTargetValue 的两个目标分数
组合。每一步只执行一个真实动作；预测后继仅用于正式候选动作评分。

闭环条件共享完全相同的 query、checkpoint、动作预算和下游组件，只改变 belief：

- `learned`：读取当前 root、当前目标孪生的事实 WIN frame；
- `uniform`：固定无信息 belief；
- `opposite`：query 不变，读取同 root 反目标孪生的事实 WIN frame；
- `same_color_donor`：读取另一 root 的同色事实 WIN frame；
- `oracle`：评估器私有的当前目标 one-hot，只量化控制 headroom；
- `oracle_opposite`：评估器私有的反目标 one-hot，只量化方向翻转上限。

donor 不能循环复用相邻边。每个 split 将排序后的 roots 固定组成互不重叠的 dyad，
dyad 内两 root 双向互作 donor。donor 效应先在 dyad 内平均后再以 dyad bootstrap，
避免共享 donor 造成伪重复。

`real` successors 只定位冻结 Value/控制器上限；正式部署条件使用 `predicted`
successors。所有注册 episode 都留在固定分母，失败和超时按配置计分。测试时所有
参数冻结，不创建 optimizer，不更新 belief，也不把 query 事件写入 evidence。

## 主指标与资格规则

直接读取机制使用 `twin_both_correct`：同一 root 的绿色和蓝色 WIN frame 都分类正确
才记为成功。oracle headroom 是 `oracle - uniform` 的闭环效率差。

headroom recovery ratio 在每次 root-bootstrap 重采样中，用 `learned - uniform` 的
平均效率差除以 `oracle - uniform` 的平均效率差；分母非正直接判失败，不能删掉该
重采样或改用绝对差。方向翻转要求 learned 首先进入当前目标，同时 opposite 首先
进入相反可见目标；任一运行未到达目标都记零。`oracle` 与 `oracle_opposite` 用相同
定义给出冻结下游的机制上限，不能替代 learned 的资格门。

winner 必须同时通过配置中的全部资格规则，包括：孪生共同读对、oracle headroom
为正、oracle 机制上限充分、恢复 oracle headroom、反目标证据导致闭环方向翻转，
以及同色 donor 相对 uniform 的跨布局收益。各阈值和区间规则只读配置。若 oracle
headroom 或 oracle 方向翻转上限失败，learned 闭环机制结论属于不可判定，并且实验
不得获得资格；不能用 learned 的偶然分数绕过下游上限检查。

此外依次删除每个训练 seed，重新计算注册的点估计、oracle headroom 与 oracle
方向翻转上限。每次遗漏都必须保持在相应阈值的正确一侧；LOSO 不另算置信区间。
该检查只排除结论由单个 seed 驱动，不能把 seed 当作独立统计样本。

## 结果解释层级

- `t7_repaired` 成功：原 V3.2 的主要问题与数据、配对采样或优化预算相容；本实验
  不进一步拆分这三项的单独因果贡献。
- `l7` 优于 `t7_repaired`：轻量读出在注册合同下更适合该弱信号，但不能外推为所有
  Transformer reader 都不适合。
- `l24` 优于 `l7`：只能说明原生 tokens 对这个轻量 reader 与训练预算更有效；不能
  声称池化 tokens 完全没有目标信息，更不能把原始 L2 距离解释成信噪比。
- train 可记忆但 selection/confirmation 不泛化：目标信号没有形成稳定的跨布局
  reader；若三个 reader 都如此，下一步改用 `pre-WIN + action + post-WIN` 的完整
  成功事件作为证据，而不是直接增加历史模块。
- 直接分类通过而 recovery 或 flip 失败：瓶颈转移到 belief 校准或冻结的
  belief-to-Value 控制接口，仍不能进入历史实验。
- 同一 reader 在 Real successors 闭环通过、Predicted successors 不通过：优先修复
  Predictor 到 Value 的部署接口；不能把失败归给 WIN-frame reader。

## 与 V3.3 的接口

只有全部资格规则通过，V3.3 才能加载 winner。允许跨阶段传递的 reader 接口只有
两个冻结 logits，顺序和 checkpoint identity 必须固定；V3.2.1 只资格认证了事实
`WIN` 真实后继画面。

reader 的内部 hidden feature、`CONTINUE` frame 或预测 frame 上的 logits 都没有在
本轮获得语义资格，不能在 V3.3 中静默当作已验证历史特征。若 V3.3 需要这些输入，
必须另建协议验证。

## 结论边界

阳性结果最多证明：在受控 SwitchDoor 中，一个受监督训练、测试时冻结的 reader，
能从一次真实成功终局读取一个目标颜色 bit，并把它用于新布局的冻结闭环控制。

它不证明历史搜索或保持、自主探索、从稀疏反馈发现未知成功条件、在线学习、
test-time learning、LLM 推理、ARC-AGI-3 能力或通用智能。
