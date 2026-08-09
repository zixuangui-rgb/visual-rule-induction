# J8：短程 predicted-latent 策略 SFT

本实验在一个包内完成：

```text
preflight → 不训练裸基线 → 两臂正式 SFT → held-out final confirmation
```

它比较两个训练预算完全相同的策略。两者都读取三帧 support、从 Q0 到当前的完整真实
query latent-action history、公开目标和五个候选动作；唯一差异是五个 one-step 分支
使用冻结 J2f 预测后果，还是把当前 latent 原样重复。

科学定义与所有正式数字以 `config/experiment.json` 为唯一事实源。人类可读解释见
`EXPERIMENT_PROTOCOL.zh.md`，服务器 Agent 的任务边界见 `CLAUDE.md`，模型 prompt 和
概念接口示例分别位于 `prompts/` 与 `examples/`。

本包同时提供科学合同与模块化参考实现：数据生成/审计、JEPA latent 读取、五动作 branch
构造、两臂 policy SFT、五候选似然评分、闭环环境适配接口与 root 级汇总。服务器可根据
真实框架与资源调整启动、并行、缓存和兼容层，但不得改变两臂的唯一差异、数据角色或统计设计。

没有性能硬门。低分、负提升或置信区间跨零都必须运行到最终确认并如实报告。

## 安装边界

J8 复用同一仓库根目录的 `visual_rule_baseline` 环境/renderer。全新 clone 中先安装仓库
根包，再安装本实验包；不要依赖开发机的 `PYTHONPATH`：

```text
python -m pip install -e '../..[image]'
python -m pip install -e .[runtime]
```

以上相对路径以本 J8 文件夹为当前目录；服务器可改用等价环境管理器。

## 运行主线

服务器 Agent 应按以下顺序使用参考 CLI，具体路径、并行方式和启动器自行适配：

1. `prepare-data`：使用包内已冻结的 6,620 条历史语义轨道排重表，生成
   16/1024/128/256 个 root，并完成可解性、隔离和渲染审计；
2. `cache-latents`：通过服务器提供的 V-JEPA batch-encoder adapter 生成受内容绑定的
   `manifest.jsonl`；
3. 只导出 preflight/train/dev 的 records；两臂各做一次 `preflight`，随后完整跑 dev
   `baseline`，不能因分数低而停；
4. 两臂分别以三个注册 seed 跑固定 3 epoch `train`；
5. 六个 checkpoint 全部冻结后，才使用 confirmation records、scenarios 和
   controls，并运行 confirmation 的 `evaluate-decisions`、
   `evaluate-rollouts` 和 predicted checkpoint 的 `evaluate-controls`；
6. 合并固定分母的原始预测/episode 后运行 `score`。正式 condition、seed、分母和 bootstrap
   均由配置自动冻结；用 `config/formal_run_registry.example.json` 填入六个真实
   checkpoint 路径，并通过 `--checkpoint-registry` 交给评分器现场核对。三个输入诊断
   只存在于 fixed panel，closed loop 只含两条正式训练臂。

参考实现不负责猜测服务器如何加载 V-JEPA 或如何部署闭环环境。服务器需要提供：

- 一个返回 `[B,49,768]` latent 的 `module:function` encoder factory，并提交与配置一致的
  encoder attestation；
- 一个满足 `evaluation.py` 中 `reset/step` 合同的环境 factory；包内已经提供
  `j8_policy.reference_environment:create_reference_environment` 作为可直接运行的规范实现；
- J6 projector、J2f、语言模型的实际路径，并在 runtime 中冻结 J6 projector SHA-256。

闭环环境 factory 只负责持有私有状态、渲染和执行动作：`reset` 返回注册 task ID 以及初始
Q0 的 896×896 RGB PNG 路径和内容哈希，
`step` 返回真实 896×896 RGB PNG 的路径与内容哈希、terminated 和 success。公开 instruction、
support latent 和 Q0 由 runner 从冻结 scenario/cache 提供；后续 RGB 由注册 encoder adapter
现场编码。runner 会先用三个注册帧确认现场 encoder 与缓存逐元素一致，并核对 reset RGB
确实重现注册 Q0。环境不得直接提供模型可见文字或 latent。

这些检查能证明“数据、cache 和闭环现场编码彼此一致”，但不能在不知道服务器
加载实现的情况下，独立证明任意 `module:function` 真的加载了指定 V-JEPA
权重。因此 encoder factory 的真实性是一个显式的服务器信任边界：执行 Agent 必须使用
受控 loader，核对配置中的 source commit 与 checkpoint SHA-256，并在最终报告中附上
现场 attestation。这是 artifact 身份要求，不是性能门。

`preflight`、`train`、`baseline`、`evaluate-decisions` 和 `evaluate-controls` 都必须同时提供
`--encoder-attestation`；命令会自动把所用 split 的 latent 与正式 PNG registry 重新核对，
不依赖操作者“记得先手工审计”。生成 cache 时必须显式选择服务器可承受的正整数
`--batch-size`，不要把 `null` 当作推荐正式设置。

包内 `upstream/prior_semantic_orbits.json` 是正式排重输入；
`scripts/build_prior_registry.py` 只用于从仓库中既有 J2--J7 artifact 复核重建，服务器正常运行
不需要再次生成它。

这些是环境适配点，不得让 RGB 像素本身、符号状态、规则、坐标、计数器或答案进入模型
prompt；RGB 只可在 runner 内部进入冻结 encoder。

训练、dev 与 confirmation 的 decision records 应分别导出。训练 checkpoint 绑定
train-only records 的哈希；确认评估则绑定 confirmation-only records，并通过固定 sample
grid 做配对，二者不应为了“哈希一致”而合并成一个带私有标签的大文件。
参考生成器在 `prepare-data` 时会物化所有 split，包括 confirmation 的私有环境文件；
所以本包的 confirmation 是对模型训练、prompt 修改和 recipe 选择隔离的 holdout，
而不是操作系统强制的“人类与 Agent 都无法提前看到”密封集。执行 Agent 不得在六个
checkpoint 冻结前阅读 confirmation 私有内容或用其调 prompt/超参；最终报告应如实
称为“J8 训练与选择未使用的 confirmation”，不宣称密码学或进程级防解盲。
数据生成会以冻结 RNG 随机旋转/镜像每个 role 的布局，并报告 D4 与 MOVE 方向分布；
不通过筛题强迫完全均匀。

## 固定训练量

每个 train root 有 16 个决策，因此每个 arm/seed 每 epoch 为 16,384 条，固定 3 epoch
即 49,152 次样本呈现。两臂各三个 seed，总计 294,912 次样本呈现。服务器可改变
microbatch、梯度累积、并行和缓存，但全局有效 batch、样本集合、epoch 与 seed 不变。
