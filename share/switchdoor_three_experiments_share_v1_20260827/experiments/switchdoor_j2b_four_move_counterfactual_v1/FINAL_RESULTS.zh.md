# SwitchDoor J2b 最终结果：同状态四 MOVE 反事实

## 1. 一句话结论

J2b 有效完成，并得到明确正结果：在 128 个未见布局中，冻结的 J2a
`query_only` predictor 不经过任何 J2b 训练，仅根据
`MOVE_UP / MOVE_DOWN / MOVE_LEFT / MOVE_RIGHT` token 的变化，就能从固定
不变的同一个 current 产生与四个真实方向对应的 next V-JEPA latent。三 seed 平均的
root-macro centered four-MOVE R² 为 **0.79185**，strict nearest-target
为 **97.98%**，四动作整体 identity assignment 为 **99.48%**。

Collapsed、opposite-token 和调用顺序控制共同表明，这个结果不能由
current-only、忽略 action、分支存储位置或调用顺序解释；输出对 action token
具有因果敏感性，而且四个 token 与正确方向后果对应。

## 2. J2b 实际检验了什么

J2a 训练时，每个 current 只配过一个成功 MOVE。因此，J2a 的正结果仍留下
一个漏洞：模型可能从 current 猜出“这个样本通常配哪个 MOVE”，却没有真正
理解四个 MOVE token。

J2b 不训练新模型，而是在同一个 support、同一个双门关闭 `q0` current 上，
分别向六个冻结 J2a checkpoint 输入四个动作。每个 root 的 query switch
四邻都是普通地板，所以四个动作都能真实成功执行，并由 oracle 独立产生四个
target。

正式主条件是 `query_only × 3 seeds`。`history × 3 seeds` 只是次级迁移
诊断，不能用于声称隐藏规则推理。

这里的“零样本反事实组合迁移”严格表示：

- 没有进行任何 J2b 参数更新；
- 没有用 J2b 数据选择 checkpoint 或 seed；
- J2a 学到的“每个 current 一个 MOVE”迁移到了“同一 current 四个 MOVE”。

它不表示模型从未在 J2a 训练中见过四种 MOVE token。

## 3. 数据和证据有效性

| 项目 | 正式结果 |
|---|---:|
| 独立 root | 128 |
| direction × rule | 2 × 4，每格严格 16 roots |
| 同状态四动作 quartet | 128 |
| 真实 MOVE target | 512 |
| 唯一 RGB 帧 / V-JEPA latent | 896 |
| 独立重放的 support transition | 256 |
| 独立重放的 MOVE transition | 512 |
| 既有可见布局 orbit | 2,112 |
| 与既有 orbit 重叠 | 0 |
| 既有精确 frame ID | 8,757 |
| 与既有 PNG 重叠 | 0 |
| J2b 参数更新 | 0 |
| 性能硬门 | 无 |

V-JEPA 使用与此前阶段相同的冻结身份：

- source commit：`204698b45b3712590f06245fbfba32d3be539812`
- checkpoint SHA-256：
  `848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d`
- 每帧 feature：`[49, 768]`、`float16`

冻结 V-JEPA encoder 只定义观测表征；action-conditioned dynamics 是由外部
J2a predictor 学到的，不能说成 V-JEPA encoder 自己学会了动作动力学。

四个 target latent 在所有 root 上都可区分：最小两两平方距离为
`56.84298`，没有 exact collision；centered 指标的最小 root 分母为
`119.17709`。

## 4. 六个冻结模型的结果

| 模型 | Centered R² | Absolute copy R² | Strict nearest | Identity assignment |
|---|---:|---:|---:|---:|
| query-only 2971 | 0.73827 | 0.75394 | 95.31% | 98.44% |
| query-only 2972 | 0.80605 | 0.80428 | 99.22% | 100% |
| query-only 2973 | 0.83123 | 0.82334 | 99.41% | 100% |
| history 2971 | 0.83981 | 0.82881 | 99.80% | 100% |
| history 2972 | 0.81309 | 0.80833 | 99.80% | 100% |
| history 2973 | 0.83344 | 0.82478 | 100% | 100% |

### 三 seed 汇总

| 条件 | Mean centered R² | Root-bootstrap 95% CI | Absolute R² | Nearest | Assignment |
|---|---:|---:|---:|---:|---:|
| query-only（主） | **0.79185** | [0.77618, 0.80574] | 0.79385 | 97.98% | 99.48% |
| history（次） | **0.82878** | [0.82223, 0.83525] | 0.82064 | 99.87% | 100% |

CI 是对 128 个 root 重采样，并对固定的三个 seed 取均值；它描述布局采样的
不确定性，不代表无限次重新训练 seed 的不确定性。

History 相对 query-only 的配对差为 `+0.1015 / +0.0070 / +0.0022`。
平均优势主要由 seed 2971 驱动，而且两个条件是分别训练的模型。因此不能把
history 的较高分数解释成“隐藏规则历史带来了稳定因果提升”。

## 5. 为什么可以判断输出对 action token 有因果敏感性

| 三 seed 均值 | Centered R² | Absolute R² | Strict nearest | Assignment |
|---|---:|---:|---:|---:|
| query-only oracle | 1 | 1 | 100% | 100% |
| query-only collapsed | 0 | -0.0601 | 25% | 0% |
| query-only opposite | -1.2228 | -0.3114 | 0.72% | 0% |
| history oracle | 1 | 1 | 100% | 100% |
| history collapsed | 0 | -0.0583 | 25% | 0% |
| history opposite | -1.2456 | -0.3179 | 0% | 0% |

证据链是：

1. 四个分支输入同一个 token 后，centered R² 精确回到 0，说明指标不会因为
   current 或模型默认输出而虚高。
2. 将上下、左右 token 对调后，R² 降到约 `-1.23`，四动作整体 assignment
   全部为 0；模型产生的差异确实绑定在正确 token 上。
3. 正序和逆序调用四个 action，六个模型均 bitwise 相同，最大差为 0，排除了
   branch slot 和调用顺序捷径。
4. `query_only` 本身已经达到 0.792，所以主结论不依赖 support history。
5. Oracle 所有关键指标为 1，说明 target 和 scorer 的 ceiling 正常。

主条件三个 seed 共 1,536 个 action branch，其中 1,505 个最近目标正确；
384 个四动作 quartet 中有 382 个取得严格唯一的正确整体 assignment。正常
预测没有 nearest tie 或 assignment tie。

## 6. 分层结果

### 动作方向

`query_only` 三 seed 的 centered R²：

| UP | DOWN | LEFT | RIGHT |
|---:|---:|---:|---:|
| 0.7866 | 0.7818 | 0.8083 | 0.7988 |

最弱的 DOWN 仍为 0.782，没有某个方向整体失效。

### Query 颜色方向

| blue→red | red→blue |
|---:|---:|
| 0.7976 | 0.7861 |

两种方向都稳定为正，只存在轻微差异。

### Assigned rule

| C0 | C1 | C2 | C3 |
|---:|---:|---:|---:|
| 0.7723 | 0.7799 | 0.8013 | 0.8138 |

本实验中 q0 的 MOVE 后果与隐藏 rule 无关，因此这些差异不能解释为规则理解，
更可能是各 cell 的布局样本波动。

## 7. 本实验支持的准确结论

推荐表述：

> 在 128 个未见 SwitchDoor 布局上，当 agent 位于双门关闭的 query switch、
> 四个相邻位置均可成功移动时，未经过任何 J2b 训练的冻结 J2a predictor
> 能从完全相同的 current 出发，根据四个 MOVE token 产生方向对应的不同
> next V-JEPA latent。主 query-only 条件三 seed 平均 centered action-effect
> R² 为 0.792，strict nearest-target 为 97.98%，四动作 identity assignment
> 为 99.48%。Collapsed、opposite-token 和调用顺序控制支持这种差异由
> action token 的正确方向映射驱动。

相较 J2a，J2b 排除了“每张 current 只对应一个 MOVE，所以模型可忽略 action”
这一关键替代解释。J2a 和 J2b 的 R² 定义不同，数值不能直接纵向比较。

## 8. 本实验不支持的结论

J2b 不证明：

- hidden-rule induction 或 history 的因果使用；
- `INTERACT` 与四个 MOVE 的完整五动作联合语义；
- open-door、blocked MOVE、撞墙或到达 goal 的后果；
- 混合动作多步 rollout；
- 导航、规划或策略学习；
- video-to-code、latent program induction；
- ARC-AGI-3 泛化；
- JEPA 优于 RGB 或其他视觉 encoder。

## 9. 仍然存在的最重要替代解释

目前已较强排除“模型不读 action”，但还没有排除一个更细的解释：

> 模型可能只学会了四个固定的方向位移模板，而没有利用超越动作和空间位置
> 模板的 current-dependent 信息。

当前所有 query 都位于开阔位置，动作总是成功移动一格；固定 7×7 网格和
salient renderer 也使方向平移非常规则。接近满分的目标身份识别说明方向
grounding 很可靠，但 centered R² 约 0.79。在 root-macro 平均下，prediction
的 centered squared error 仍约为 target centered energy 的 20.8%；这不是
“20.8% 的 latent 维度预测错误”。

## 10. 推荐的下一步

下一步最有信息量的不是立刻增加更复杂训练，而是做一个轻量的
**fixed-template falsification**：

1. 只用 J2a train split 计算每个 MOVE 的平均 latent residual，在 J2b 上
   作为 state-independent per-action baseline；
2. 增加 `action × agent grid position` 的位置条件平均 residual；否则全局
   平均可能仅因 agent 绝对位置不同而被不公平削弱；
3. 对冻结 predictor 做 position-matched donor-current residual swap：保留
   receiver current 和正确 action，从相同 agent 位置、不同布局的 donor
   current 取得 normalized delta；不匹配位置的 donor 只作辅助诊断；
4. 将这些条件与原 J2b prediction 在同一 scorer 下作 root 配对比较。

模板参数只能从 J2a train 拟合，donor 配对必须事前固定，不能查看 J2b target。
由于这个诊断是在看到 J2b 结果后提出，复用当前 128 roots 只能算探索性分析；
若要形成新的确认性结论，应冻结协议并生成新 roots。

如果固定模板已经接近 0.792，J2b 主要证明的是方向模板；如果原模型明显领先
位置条件模板，且 matched donor swap 明显下降，只能进一步支持在当前
clear-q0 分布内存在超越 action/position template 的 current-dependent
residual。要检验更一般的 state-conditioned dynamics，随后应比较同一 MOVE
在 clear 与 blocked 状态下的后果反转。

## 11. 复现与审计身份

- `SCIENTIFIC_FREEZE.json` SHA-256：
  `dc7248f132259f3f154768dba975798be50fadeb48884177e3df03aa942e9121`
- confirmation evidence SHA-256：
  `f514569fb5e094459f76b3be5f59285196b8169adad24765ba01f8ebfe2172d5`
- evaluation summary SHA-256：
  `9bc518bcb93320b1bac79ce743a7dbcc0bbf6717d7936e4da86c0ca052bc0cf4`
- final audit SHA-256：
  `05f9cce40bc722b4fa639f5562e64f36b132161b204a7fc968dfa2b6c9c2cf91`

完整六模型评估重复运行一次时，执行日志记录的 summary SHA 在运行前后均为
上述值；最终审计在第二次评估之后重新执行并通过。
