# Stage 1B-replay v2：Prior-conflict fixed-reader replay

状态：**实验包参考实现；尚未产生本协议的服务器正式结果。**

本包不训练新模型。它只读继承 Stage 1B-replay v1 已冻结的 adapted 五 reader 与温度，
生成 fresh 四格 history bank，并检验：一个不接收 prior 的 factual-history reader output 在 L2
开始时替换强错误 planner prior 后，是否真的改善后续动作。

```text
真实 L1 successor RGB、action、factual status、order
  -> 冻结 V-JEPA / T7 / adapted five-reader ensemble
  -> [p_green, p_blue]
  -> 替换 L2 planner 的 level-start prior 一次
  -> 冻结 Stage 1A known-dynamics loop
  -> first intent、真实 action trace、cost 与 efficiency
```

完整科学合同见 `EXPERIMENT_PROTOCOL.zh.md`；机器科学事实源是
`config/experiment.json`；服务器执行边界见 `CLAUDE.md`；唯一回传字段合同见
`SERVER_RETURN_TEMPLATE.zh.md`。README 不另设阈值或结论规则。

## 包结构

```text
README.zh.md
EXPERIMENT_PROTOCOL.zh.md
CLAUDE.md
SERVER_RETURN_TEMPLATE.zh.md
config/experiment.json
config/runtime.example.json
examples/model_visible_history.json
src/switchdoor_stage1b_prior_override/
tests/test_core.py
```

本包有意复用相邻 v1 包中的冻结 reader、V-JEPA/T7 cache 接口、renderer 与 Stage 1A binding，
不复制 v1 的训练、scratch、zero-shot 或 calibration 实现。运行时 data、frames、cache、belief、
rows、trace、bootstrap 与 receipts 不进入 Git，全部留在服务器。

## 本地最短核验

从本目录运行：

```bash
python3 -m pip install -e ../stage_01b_history_reader_replay_v1 -e '.[test]'
python3 -m pytest
python3 -m switchdoor_stage1b_prior_override validate-config
python3 -m switchdoor_stage1b_prior_override --help
python3 -m switchdoor_stage1b_prior_override smoke --help
```

本地 smoke、synthetic reader 或小 bank 只能证明参考实现和合同闭合，不能写成模型结果。

## 服务器输入

服务器需要能够读取：

- 本包和相邻 Stage 1A、Stage 1B-v1 源码，以及 Stage 1A audited data 与完整 v1 root banks；
- v1 唯一 server-return Markdown；绑定时可用它采纳历史 core 证据锚，最终
  `score-confirmation --v1-server-return ...` 会再读原文并独立复核 live gate；
- v1 freeze receipt、五个 adapted checkpoint 与 V3.3 checkpoint；
- 用于精确重建 history RGB 的冻结 V3.3 renderer 源码（路径可迁移）；
- 注册 V-JEPA source/checkpoint；
- 可写的 data、cache 和 artifact 目录。

复制 `config/runtime.example.json` 到 artifacts 下并填写实际路径。runtime 文件只记录环境与
路径，不改变科学合同；凭据使用服务器环境变量，不写入最终 Markdown。

## 注册执行顺序

各命令参数以 `--help` 为准。推荐按以下顺序执行，不得跳过 model-free assay：

```bash
python3 -m switchdoor_stage1b_prior_override validate-config
python3 -m switchdoor_stage1b_prior_override bind-reader --help
python3 -m switchdoor_stage1b_prior_override run-preflight --help
python3 -m switchdoor_stage1b_prior_override run-dry-run --help
python3 -m switchdoor_stage1b_prior_override prepare-confirmation --help
python3 -m switchdoor_stage1b_prior_override verify-data --help
python3 -m switchdoor_stage1b_prior_override cache-reader-logits --help
python3 -m switchdoor_stage1b_prior_override infer-beliefs --help
python3 -m switchdoor_stage1b_prior_override run-replay --help
python3 -m switchdoor_stage1b_prior_override score-confirmation --help
```

`run-preflight` 必须证明 learned-model call 为零。只有它通过，才运行一次非证据 dry-run。
`prepare-confirmation` 随后一次性暴露 fresh bank，并在任何正式 learned inference 前完成
confirmation model-free assay。assay 无 headroom 是合法有效性停止，不是 reader 阴性。
执行器首次验证时会从冻结 Stage 1A 对 raw assay branches 和 history/RGB 做精确重建，
之后可复用与源工件哈希绑定的 audit receipt，不重复消耗相同资源。

本包没有 `train-readers`、`freeze-reader` 或 `calibrate` 命令。dry-run 和 confirmation 输出
均不得用于改变 inherited checkpoint、温度、generator、threshold、arm、scorer 或分母。

## 资源与恢复

正式计算先按唯一 frame 缓存 V-JEPA/T7，再按 prefix/intervention 缓存五 seed belief；九 arms
只做 CPU symbolic replay。评分重放保存的 belief 和 L2 branch，不应再次全量运行神经 reader。

服务器可以调整 CUDA/PyTorch 版本、device、batch、分片、缓存路径、checkpoint 实际路径、
Slurm/容器与断点恢复。恢复只能补同一身份下的缺失工作，不能根据正确性选择性重跑。

## 唯一回传

最终只返回：

`STAGE_01B_REPLAY_V2_SERVER_RETURN.zh.md`

该文件必须由本包 renderer 从 canonical score、runtime ledger 与 artifact receipts 确定性生成；
正文和末尾 JSON 使用同一对象。服务器保留原始工件，Markdown 只登记其可解析路径、大小、
SHA-256、producer 和验证状态。

只有报告状态为 `QUALIFIED_STAGE1B_REPLAY_V2` 才授权另建 Stage 1B-live 协议。v2 panel 通过但
最终评分时无法从原 v1 server-return 重新机器验证 core evidence，只能得到
prior-conflict 的窄结果，不授权 live。
