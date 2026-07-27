# Claude Code 服务器交付包：从这里开始

## 1. 这个目录是什么

Git 仓库根目录就是本次实验的完整源代码交付单元。服务器只需要克隆这个
仓库，不需要再从开发机的父目录、其他项目目录或聊天记录中寻找补充文件。

当前唯一正式实验身份是：

```text
protocol_id:
qwen35-9b-switchdoor-rgb-lora-thinking-ablation-v3

model:
Qwen/Qwen3.5-9B

revision:
c202236235762e1c871ad0ccb60c8ee5ba337b9a
```

本地历史目录名中的 `2b` 和 `v1` 不是当前实验身份。服务器克隆 GitHub
仓库后，目录通常会直接叫 `visual-rule-induction`。

当前状态是 `IMPLEMENTATION_APPROVED_NOT_RUN`：代码、合同和本地无模型测试
已经准备好，但真实 9B 模型、H800、Stage A、G5 和 LoRA 尚未在本仓库中
运行。任何真实成绩都必须由服务器现场产生。

## 2. 包内有什么

```text
visual-rule-induction/
├── CLAUDE.md             Claude Code 自动读取的执行边界
├── README.zh.md          人类可读的项目总览
├── handoff/              本交付入口、机器清单和源文件哈希
├── config/               冻结协议、协议锁、renderer、Schema、服务器模板
├── docs/                 实验、数据、模型、评测、恢复和来源记录
├── prompts/              正式 Prompt
├── src/                  环境、数据、Qwen、LoRA、评测和编排实现
├── tests/                无模型合同、回归和端到端测试
├── scripts/              安装、smoke、交付核验和服务器入口
├── prepared/README.md    数据目录说明；正式数据由服务器生成
└── runs/README.md        运行目录说明；正式结果由服务器生成
```

`handoff/PACKAGE_MANIFEST.json` 描述必须存在的入口和禁止提交的运行时文件。
`handoff/SOURCE_MANIFEST.sha256` 记录除自身以外的全部 Git 源文件哈希。
这两份文件用于传输完整性检查，不替代正式实验的
`config/protocol.lock.json` 或服务器生成的 release signature。

## 3. 收到仓库后的第一组命令

在做任何修改、安装依赖、生成数据或加载模型以前，从仓库根目录运行：

```bash
python3 scripts/verify_handoff.py --require-clean
git status --short --branch
git rev-parse HEAD
```

第一条命令应输出 `HANDOFF_VERIFICATION_PASS`。它检查：

- 协议 ID、模型 ID 和 revision 是否与交付清单一致；
- 必需文件是否存在、是否为普通文件、是否仍位于仓库内；
- 每个源文件是否与交付时的 SHA-256 一致；
- Git checkout 中是否缺少未登记的 tracked 文件；
- 交付清单是否意外包含 `server.local.json`、模型、prepared data、run
  结果、缓存、密钥或虚拟环境。
- 当前验证对象是否为一个已有 commit 的干净 Git checkout，而不是只存在于
  本机 index 或 working tree 中的未提交版本。

如果失败，先保存完整错误和 Git 状态，不要修改协议或跳过检查。

## 4. Claude Code 的阅读顺序

只需要先完整阅读：

1. `CLAUDE.md`
2. `config/protocol.json` 和 `config/protocol.lock.json`
3. `docs/PROVENANCE_AND_DECISIONS.zh.md`
4. `docs/13_V3_9B_THINKING_ABLATION.zh.md`
5. `docs/05_SERVER_HANDOFF_AND_RUNBOOK.zh.md`

其余文档按问题查阅。原始会议录音、外部会议纪要和早期实验计划不是运行时
依赖；必要决策已经整理进包内的来源与决策记录。不要因为看见来源文件名就
向开发机索取外部文件。

`--require-clean` 只用于刚 clone/checkout 后的正式交付验收。服务器随后创建
被 Git 忽略的 `server.local.json`、prepared data 和 run artifacts 不会污染
tracked source；若 Claude Code 修改任何 tracked 源文件，必须按变更控制
记录，旧交付哈希不再代表修改后的 checkout。

## 5. 服务器环境应怎样补齐

本仓库故意不提交模型权重、CUDA wheel、prepared data、运行结果和服务器
私有路径。Claude Code 应先观测服务器，再：

1. 复制 `config/server.example.json` 为被 Git 忽略的
   `config/server.local.json`；
2. 只填写真实 Python、仓库、模型缓存、prepared、runs、GPU 和调度信息；
3. 按服务器 CUDA/driver 安装兼容的 PyTorch、Transformers、PEFT 等依赖；
4. 运行静态测试、CLI `--help` 和 mock smoke；
5. 严格按协议状态机完成 preparation；
6. G0–G4 全部现场通过并冻结 release 后，再开始 formal phase；
7. Stage A 完整封存以前不得执行任何 optimizer step。

环境接线可以适配，科学协议不能静默改变。若服务器必须换模型、量化、减少
数据、改变 Prompt、LoRA 配方、seed、门槛或顺序，应停止并提交 blocker，
而不是在同一个 v3 run 中继续。

## 6. 最小启动检查

下面命令都不加载 Qwen：

```bash
PYTHONPATH=src python3 -m switchdoor_mvp \
  --protocol config/protocol.json \
  --server config/server.example.json \
  validate

./scripts/bootstrap_env.sh --help
./scripts/smoke_test.sh --help
./scripts/verify_release.sh --help
./scripts/server_entry.sh --help

PYTHON_BIN=/absolute/path/to/server/python ./scripts/smoke_test.sh
```

这里使用 `server.example.json` 的 `VALID` 只证明协议和配置模板结构可解析；
输出中的 `server_paths_resolved=false` 是预期结果，不代表服务器环境或
`SERVER_PREFLIGHT` 已通过。真实运行必须改用已现场填写并核对的
`server.local.json`。

正式服务器运行的完整参数、阶段顺序、阻断与恢复规则以
`docs/05_SERVER_HANDOFF_AND_RUNBOOK.zh.md` 和当前 CLI `--help` 为准，不要
只根据本页拼接命令。

## 7. 交付边界

本次 Git 交付包含“复现实验所需的全部源文件”，但不包含下列必须在服务器
现场产生或配置的内容：

- `config/server.local.json`
- `.env`、token、API key 或其他凭据
- Qwen 模型与 Processor 权重
- Python 虚拟环境和 CUDA/PyTorch 安装
- `prepared/` 下的正式数据
- `runs/` 下的预测、checkpoint、adapter、receipt 和报告

这些缺失是设计边界，不是漏传。若完整性验证通过，Claude Code 可以仅凭本
仓库和服务器环境继续工作。
