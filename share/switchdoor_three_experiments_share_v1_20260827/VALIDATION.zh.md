# 分享包核验记录

核验日期：2026-08-27。

## 包级完整性

`python3 verify_package.py`：

```text
status: PACKAGE_OK
registered experiments: 3
files checked: 1332
JSON files parsed: 53
JSONL rows parsed: 21024
```

检查同时确认包中没有 `.venv`、`.pytest_cache`、`__pycache__` 或 `cache` 目录。

## 子实验测试

| 实验 | 核验 | 结果 |
|---|---|---|
| RGB 状态表征 | 原包 pytest 测试集 | **50 passed** |
| 动作条件单步预测器 | 原包 pytest 测试集 | **7 passed** |
| 结构化规则读取器（LLM） | 原包 unittest 测试集 | **19 passed** |
| 结构化规则读取器（LLM） | `validate-config` | passed |
| 结构化规则读取器（LLM） | `audit-bundle` | 64 roots、256 tasks、1024 requests，passed |

这些测试验证的是代码和实验合同，没有重新加载 V-JEPA/Qwen、重新训练模型或重新执行服务器
LLM 请求，因此不能被解释成三项模型结果的新复现。

## 已知且明确保留的限制

- J4C 原始服务器 responses/report 不在源工作区；LLM 数字保持服务器报告转录等级；
- 为缩小分享体积，未包含模型权重和可再生成的 feature cache；
- J2b 的严格重新前向需要原项目中的冻结 J2a/J1 依赖；
- RGB 实验只随包提供少量示例图，完整图片库需按冻结配置生成或从原工件取得。
