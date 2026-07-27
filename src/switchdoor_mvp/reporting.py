"""Deterministic human-readable reports from frozen machine artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .artifacts import StageReceipt, atomic_write_json, atomic_write_text, utc_now


def _json_block(value: object) -> str:
    return "```json\n" + json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n```"


def render_results_report(
    *,
    protocol: Mapping[str, Any],
    run_manifest: Mapping[str, Any],
    receipts: Sequence[StageReceipt],
    result_summary: Mapping[str, Any],
    preparation_receipts: Sequence[StageReceipt] = (),
    report_stage_in_progress: bool = False,
) -> str:
    """Render without recomputing or silently interpreting any metric."""

    all_receipts = (*preparation_receipts, *receipts)
    completed = [
        receipt.stage for receipt in all_receipts if receipt.status == "COMPLETED"
    ]
    non_completed = [
        {"stage": receipt.stage, "status": receipt.status}
        for receipt in all_receipts
        if receipt.status != "COMPLETED"
    ]
    expected_order = list(protocol["execution"]["formal_order"])
    if len(completed) != len(set(completed)):
        raise ValueError("report receipts contain duplicate stage names")
    if any(stage not in expected_order for stage in completed):
        raise ValueError("report receipts contain an unknown stage")
    fully_complete = completed == expected_order or (
        report_stage_in_progress
        and expected_order[-1:] == ["REPORT"]
        and completed == expected_order[:-1]
    )
    validity = result_summary.get("validity", {})
    decisions = result_summary.get("decision", {})
    lines = [
        "# Qwen3.5-9B Switch-Door Thinking/LoRA 实验结果",
        "",
        f"- 协议：`{protocol['protocol_id']}`",
        f"- Release signature：`{run_manifest.get('release_signature', 'UNKNOWN')}`",
        f"- 报告生成时间（UTC）：`{utc_now()}`",
        f"- 正式流程完整：`{str(fully_complete).lower()}`",
        (
            "- REPORT receipt：`将在本报告文件通过不可变输出校验后落盘`"
            if report_stage_in_progress
            else "- REPORT receipt：`按传入 receipts 记录`"
        ),
        f"- 准备阶段 receipts：`{len(preparation_receipts)}`",
        f"- 冻结后 receipts：`{len(receipts)}`",
        "",
        "## 先读结论边界",
        "",
        str(protocol["claim_boundary"]["allowed_claim"]),
        "",
        "本实验不能支持以下结论：",
        "",
    ]
    lines.extend(
        f"- {claim}" for claim in protocol["claim_boundary"]["forbidden_claims"]
    )
    lines.extend(
        [
            "",
            "## 阶段状态",
            "",
            f"已完成：{', '.join(completed) if completed else '无'}",
            "",
        ]
    )
    if non_completed:
        lines.extend(["未完成或阻塞：", "", _json_block(non_completed), ""])
    lines.extend(
        [
            "## 有效性",
            "",
            _json_block(validity),
            "",
            "只有 G0–G4 全部有效时，Stage A/Stage B 的能力分数才可解释。"
            "G5 只决定是否允许进入正式 LoRA，不是模型能力结论。",
            "",
            "## 冻结模型、LoRA 与对照结果",
            "",
            _json_block(result_summary.get("metrics", {})),
            "",
            "强负对照硬门只使用 `blank_image`、`final_frame_only` 和"
            "`cross_episode`。`action_shuffle` 仅作为诊断结果报告，不进入"
            "15 个百分点硬门。",
            "",
            "## 预声明决策",
            "",
            _json_block(decisions),
            "",
            "## 服务器运行事实与偏差",
            "",
            _json_block(run_manifest.get("runtime_facts", {})),
            "",
            "服务器路径、GPU 分配和调度器属于环境层；任何影响模型、数据、"
            "Prompt、训练或评分的改动都不能作为环境适配静默生效。",
            "",
            "## 原始机器摘要",
            "",
            _json_block(dict(result_summary)),
            "",
        ]
    )
    return "\n".join(lines)


def write_results_report(
    *,
    output_dir: Path,
    protocol: Mapping[str, Any],
    run_manifest: Mapping[str, Any],
    receipts: Sequence[StageReceipt],
    result_summary: Mapping[str, Any],
    preparation_receipts: Sequence[StageReceipt] = (),
    report_stage_in_progress: bool = False,
) -> tuple[Path, Path]:
    """Write machine JSON and Markdown atomically, refusing silent overwrite."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "results_summary.json"
    markdown_path = output_dir / "RESULTS.zh.md"
    if json_path.exists() or markdown_path.exists():
        raise FileExistsError("refusing to overwrite an existing final report")
    atomic_write_json(json_path, dict(result_summary))
    atomic_write_text(
        markdown_path,
        render_results_report(
            protocol=protocol,
        run_manifest=run_manifest,
        receipts=receipts,
            result_summary=result_summary,
            preparation_receipts=preparation_receipts,
            report_stage_in_progress=report_stage_in_progress,
        )
        + "\n",
    )
    return json_path, markdown_path


def render_blocker_report(
    *,
    protocol: Mapping[str, Any],
    stage: str,
    error_type: str,
    error: str,
    guidance: str,
    runtime_facts: Mapping[str, Any],
) -> str:
    return "\n".join(
        [
            "# 实验阻塞报告",
            "",
            f"- 协议：`{protocol['protocol_id']}`",
            f"- 阶段：`{stage}`",
            f"- 错误类型：`{error_type}`",
            "",
            "## 发生了什么",
            "",
            error,
            "",
            "## 建议处理",
            "",
            guidance,
            "",
            "不得通过更换模型、修改 Prompt、降低 gate、增加 retry 或读取"
            "final 私有答案来绕过该阻塞。",
            "",
            "## 已知运行环境",
            "",
            _json_block(dict(runtime_facts)),
            "",
        ]
    )


def write_blocker_markdown(
    path: Path,
    *,
    protocol: Mapping[str, Any],
    stage: str,
    error: BaseException,
    guidance: str,
    runtime_facts: Mapping[str, Any],
) -> Path:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite blocker report: {path}")
    atomic_write_text(
        path,
        render_blocker_report(
            protocol=protocol,
            stage=stage,
            error_type=type(error).__name__,
            error=str(error),
            guidance=guidance,
            runtime_facts=runtime_facts,
        )
        + "\n",
    )
    return path
