# 交付包说明

本分支是独立交付根，不依赖旧 `qwen3_5_2b_switchdoor_rgb_lora_v1` 分支。

服务器收到后先运行：

```bash
python3 scripts/verify_package.py --require-clean
```

正式科学输入：

- `config/protocol.json`
- `config/protocol.lock.json`
- `config/renderers.json`
- `config/prediction.schema.json`
- `prompts/legacy.txt`
- `prompts/operational.txt`
- `src/switchdoor_state_eval/`

执行与理解材料：

- `CLAUDE.md`
- `README.zh.md`
- `docs/`
- `tests/`
- `scripts/`

服务器必须自行补齐：

- 匹配 CUDA 的 Python/PyTorch；
- Transformers/Accelerate/Pillow/Safetensors；
- 模型 cache；
- `config/server.local.json` 的绝对路径；
- 真实 prepared/runs 输出目录。

不需要向开发机索取会议纪要、旧实验数据、旧报告或父目录文件；必要决策已经
写入本包。
