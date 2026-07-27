# 最终一致性核查记录（2026-07-25）

> 历史文档警告：本文只记录 2026-07-25 的 v1 核查。2026-07-27 人工看图发现
> agent 遮挡开关颜色，v1 prepared data、9,280-probe 设计、旧 G3、哈希和
> 所有“已通过”记录均已废止。随后形成的 v2 也已被当前
> `qwen35-9b-switchdoor-rgb-lora-thinking-ablation-v3` 取代。当前执行必须
> 以 `config/protocol.json`、`config/protocol.lock.json` 和 `docs/13_...`
> 为准；本文不得作为当前运行规范或 release 证据。

## 1. 核查结论

截至 2026-07-25，本实验包已经完成一轮从研究问题、冻结协议、数据生成、
评测统计到服务器执行器的交叉核查。

在**不加载真实 Qwen checkpoint、不使用 CUDA/H800、不执行 LoRA 训练**的
本地可验证范围内：

- 未保留已知的 P0 或 P1 问题；
- 130/130 项单元、合同、集成和负向篡改测试通过；
- 两次独立正式规模数据构建得到相同的语义哈希和 artifact manifest 哈希；
- 机器可读协议、文档、Prompt、实现和测试已经同步到同一实验定义；
- 当前包可以交给服务器 Claude Code 进行现场 preparation，但还不能把任何
  Qwen、G3/G4、Stage A、LoRA 或 H800 结论标记为已完成。

这里的“未保留已知 P0/P1”只针对当前 checkout 的静态与无模型审查范围。
服务器依赖、真实模型接口、显存、吞吐和数值行为尚未被本机观测，必须由正式
门禁现场补证。

## 2. 与项目方向是否一致

本实验只验证桂子轩当前负责的最小问题：

> Qwen3.5-2B 能否仅凭按动作对齐的 RGB 历史推断固定程序中的两个未知规则
> 参数，以及语言侧 LoRA 是否能在未见场景上稳定改善这一能力？

它与会议方向的关系是：

- 保留了“由观测历史反推隐藏规则/程序参数”的核心；
- 先使用模型原生视觉能力，不在第一步引入 JEPA；
- 代码空间收缩为已知 executor 加两个离散参数，而不是开放式代码生成；
- 先做 frozen baseline，再做同模型 LoRA 配对比较；
- 结果用于决定下一步是否值得扩大规则空间、模型规模或加入 JEPA 表征。

它明确**不声称**解决完整 ARC-AGI-3，也不验证开放代码生成、代码到视频、
EM 联合训练、JEPA 世界模型或 3B–8B 扩展。这样能够使一次轻量实验得到的
结论与证据强度相匹配。

## 3. 当前冻结实验定义

### 3.1 输入与输出

普通 episode 输入为按当前模板生成的 6 或 8 张 RGB 帧及相邻帧动作；协议
允许的上限是 8 action/9 frame。单帧 perception calibration 和
`final_frame_only` control 只输入 1 张图，compatibility smoke 则显式构造
9 张图验证上限。因此，不同 condition 不能被笼统地视为相同帧数。正式规则
输出必须是仅含两个字段的严格 JSON：

```json
{
  "switch_mapping": "same_color",
  "door_response": "toggle"
}
```

重复键、额外字段、Markdown fence、自然语言说明、NaN/Infinity 或非法候选值
均记为 parse failure，不做事后修复。

### 3.2 隐藏规则

规则空间固定为两个二元参数，共四种配置：

- `switch_mapping`: `same_color` / `cross_color`
- `door_response`: `open_only` / `toggle`

同一个 scenario group 的地图、起点、对象位置、动作模板和渲染完全相同，只
改变隐藏规则。四条 episode 不能被当作四个独立样本；统计和 bootstrap 的
独立单位是 scenario group。

### 3.3 主比较

- Stage A：完全冻结的 Qwen3.5-2B RGB baseline；
- Stage B：同一 base、同一视觉路径、同一输入和解码合同下的语言主干 LoRA；
- LoRA 固定三个 seed，checkpoint 只能依据 dev 选择；
- final 数据只在完整训练与选择结束后评分；
- Stage A 的正式预测与评分必须发生在第一个 optimizer step 之前。

Oracle-symbolic、final-frame-only、action-corrupted、cross-episode history 和
规则使用探针用于定位因果链条，不替代主指标。

## 4. 本轮发现并修复的关键问题

### 4.1 私有行为探针曾与可见 history 重合

旧实现的 private probes 和 rule-use 中存在已见过的
`before_state + action`，因此不能严格支持“未见行为验证”。现已：

- 冻结 `switchdoor-transition-input-v1` 签名；
- 签名精确绑定 `world_spec + before_state + action`，不包含规则标签或输出；
- 每条 episode 生成恰好 20 个 panel 内不重复、与可见 history 不相交的
  private probes；
- 16 条 rule-use transition 同样强制 history-disjoint；
- 从落盘 scorer 数据重新计算重合、重复、gold replay、错误规则拒绝和成对
  可区分性；
- 增加把 probe 篡改为可见 transition 后必须失败的负向测试。

正式规模重建结果为 464 条 episode、9,280 个 private probes，history
overlap=0、panel duplicate=0；16/16 条 rule-use transition overlap=0。

### 4.2 PEFT 默认可能把 BF16 adapter 提升为 FP32

仅把 base model 设为 BF16 并不能证明 LoRA 参数也是 BF16。现已在 adapter
创建和重载时显式设置 `autocast_adapter_dtype=False`，并逐 tensor 核验：

- 参数名只属于冻结的语言主干 LoRA target；
- dtype 全部为 `torch.bfloat16`；
- shape、numel、dtype 分布、总参数量、可训练比例和 names hash 与训练合同
  一致；
- 保存后重载再次现场检查。

这与 PEFT 官方说明的默认 adapter dtype 行为一致：
[PEFT Model API](https://huggingface.co/docs/peft/en/package_reference/peft_model)、
[PEFT troubleshooting](https://huggingface.co/docs/peft/en/developer_guides/troubleshooting)。

### 4.3 九帧视觉请求可能被 Processor 静默漏图

仅检查存在 `pixel_values` 不足以证明九张帧都进入模型。输入合同现在要求
九帧请求对应 `image_grid_thw.shape == (9, 3)`；单图校准则必须为
`(1, 3)`。同一合同覆盖 compatibility probe、SFT 编码和正式推理，并有
“九帧被压成一帧必须失败”的负向测试。

多图消息采用 Hugging Face 官方多模态 chat content 结构：
[Transformers multimodal chat templates](https://huggingface.co/docs/transformers/en/chat_content_patterns)。

### 4.4 preparation 后环境或模型资产可能漂移

旧流程可能在 preflight 后更新 Transformers、PEFT、CUDA 或模型缓存，再沿用
旧 environment lock。现已在 compatibility、G3/G4、freeze 和 formal 入口
重复核验稳定环境身份与模型资产 manifest。

若包版本、CUDA、driver、GPU 能力或 runtime 事实变化，必须登记新的 environment
deviation ID，从 preflight 创建新的 preparation signature；不能 resume
旧 preparation。模型 cache 中任意受保护资产变化也会 fail closed。

### 4.5 同一 phase 曾缺少跨进程单写者约束

stage receipts 的写一次合同不能单独阻止两个进程同时进入同一 phase。执行器
现使用非阻塞 OS `flock`；同一 phase 同时只能有一个 writer。进程退出后由
操作系统释放锁，不允许通过手工删除锁文件绕过。

### 4.6 G3 视觉校准覆盖不足

旧 fixture 只覆盖 agent 位于普通地板，不能充分校准交互时最关键的
agent-on-switch 图像。32 张正式 fixture 现在全部为 agent-on-switch：
红、蓝各 16 张，并覆盖四种门状态。

### 4.7 服务器曾依赖仓库外的会议与计划文件

旧 provenance 封装要求服务器 checkout 之外还存在原始会议纪要和早期实验
计划，这既妨碍独立克隆运行，也会把不应公开的研究材料变成隐式运行依赖。
现已改为：

- 仓内 `docs/PROVENANCE_AND_DECISIONS.zh.md` 保存经过审慎整理的来源身份、
  哈希、批准决策和证据边界，不包含原文；
- protocol 精确绑定该文件的固定路径与逐字节 SHA-256，并声明原始材料不是
  runtime 输入；
- preparation signature、prepared locks、release source records 和 formal
  当前-checkout 复核都包含该记录；
- 缺失、篡改、旧 provenance 字段、路径逃逸、symlink、错误
  `repository_root` 或 release 漏绑都会 fail closed；
- protocol lock 另存不含 `status/provenance` 的 scientific-contract hash，
  证明本次只是来源封装迁移，没有偷改模型、数据、LoRA、指标或执行顺序。

## 5. 数据复现证据

正式规模 prepared tree 在两个独立输出根目录分别生成并审计，结果均为：

- 116 个 scenario group；
- 464 条 episode；
- 9,280 个 private probes；
- 32 张 perception fixture；
- public split episode 数：calibration 16、train 256、dev 64、final 128；
- G5 tiny-overfit 是从 train 冻结抽取的 4 个完整 group、共 16 条 episode，
  不是第五个数据 split；
- 无 symlink；
- 每棵树 3,167 个受 artifact manifest 管理的文件；
- exact inventory 与 artifact manifest 一致。

两次构建的目录逐文件比较无差异，且共同得到：

- 语义 SHA-256：
  `a6902c4b47a4b988bc8776a846c8f4e1658a28ce0793392bd1042abf67ee1b8e`
- artifact manifest SHA-256：
  `c621bcff2931447183a1c78998ade62de5e2b9098c80c8602830ebd6748555da`

迁移前后 `public/`、`trainer_only/`、`scorer_only/` 和 `controls/` 四棵科学
数据树逐文件完全一致。身份哈希仍按设计更新，因为 semantic hash 绑定完整
protocol source，artifact manifest 还新增了仓内 provenance lock；不能把
旧 hash 冒充当前 release。

协议锁当前为：

- canonical JSON SHA-256：
  `360e5af3070a550dbd235d47a928132ccbdd1024e1df519312f74572eb35bbb3`
- source file SHA-256：
  `5cafa5697d2b33ec88b01b9ee269616f6ecc268271ea99ecb9368c6179a94e9a`
- scientific contract SHA-256（排除 `status` 与 provenance 封装）：
  `1c265672f2abafb542351a2715c0c849de18ddf67717f8d31515bcfa3addc1e3`
- provenance decision record SHA-256：
  `533130ae57602522e2fbbc7b545f65c1932b6c952e99249aac9cafacd588fc7d`

这些值只适用于当前代码、协议和 renderer 快照。服务器 checkout 有任何相关
变化，都必须重新生成、重新审计并使用现场产生的 release signature。

## 6. 本地验证清单

本轮最终执行并通过：

- `python3 -m unittest discover -s tests -v`：130/130；
- Python 源码 `compileall`；
- 四个配置/锁 JSON 与五个 JSON Schema 的语法解析；
- 所有 shell 脚本 `bash -n`；
- 顶层 CLI、全部子命令和四个服务器脚本的 `--help`；
- mock smoke；
- Markdown fence 和本地相对链接检查；
- 常见占位标记残留扫描；
- 正式数据的双构建、落盘审计、精确 inventory、无 symlink 和目录一致性比较。

130 项测试不仅覆盖正向路径，也覆盖协议篡改、额外文件、路径逃逸、标签泄漏、
错误分母、伪造 gate、prediction 篡改、probe 重合、FP32 LoRA、模型资产变化、
环境漂移、九图漏图、checkpoint 重载不一致和并发 writer 等负向场景。

## 7. 服务器现场仍必须补证

以下内容不能由本地无模型测试替代：

1. 固定 revision
   [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)
   能被服务器实际 Transformers 版本加载；
2. Torch、TorchVision、Transformers、PEFT、CUDA 和 driver 组合兼容；
3. BF16、多图片 generation、最长九帧输入与严格 JSON 实际通过；
4. LoRA 注入后 forward、backward、optimizer、保存和干净 base 重载通过；
5. 单卡显存足够，T20/T50 能支持预期时限；
6. 服务器是否需要三 seed 并行外层 wrapper。当前 reference adapter 默认顺序
   执行，四张 GPU 不会被自动并行利用；
7. `local_files_only=True` 能阻止模型下载，但安全意义上的断网仍须由 Slurm、
   容器或操作系统网络策略保证。

任何一项失败都应产生 blocker 或登记允许的环境偏差，而不是临时量化、换
checkpoint、删数据、改 LoRA 配方或降低 gate。

## 8. 交付判定

当前判定为：

> **可以进入服务器 preparation；不可以跳过 gates 直接跑正式矩阵；不可以
> 把本地验收描述为真实 Qwen/LoRA 实验结果。**

服务器 Claude Code 应从 `CLAUDE.md` 和
`docs/05_SERVER_HANDOFF_AND_RUNBOOK.zh.md` 开始，先填写环境配置、查看所有
`--help`、执行 preflight 和 compatibility，再由标准 12-stage reference
adapter 按 receipts 推进。机器可读协议 `config/protocol.json` 是科学真值源；
本文是当前快照的核查记录，不覆盖协议。
