"""Render the machine results into a compact, self-contained Chinese report."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .common import atomic_write_text, canonical_json_text, read_json, sha256_file


def _percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _score_table(scores: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "| 条件 | full exact | door joint | agent | red door | blue door | parse | 视觉 token | latency(s) | peak GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for score in scores:
        condition_id = score["condition"]["condition_id"]
        lines.append(
            "| "
            + " | ".join(
                (
                    condition_id,
                    f"{score['full_state_exact_count']}/36 ({_percent(score['full_state_exact'])})",
                    f"{score['door_joint_exact_count']}/36 ({_percent(score['door_joint_exact'])})",
                    _percent(score["field_accuracy"]["agent_on_switch"]),
                    _percent(score["field_accuracy"]["red_door"]),
                    _percent(score["field_accuracy"]["blue_door"]),
                    f"{score['parse_count']}/36 ({_percent(score['parse_rate'])})",
                    ", ".join(
                        str(item)
                        for item in score["processor_runtime"][
                            "visual_token_counts"
                        ]
                    ),
                    f"{score['processor_runtime']['mean_latency_seconds']:.3f}",
                    f"{score['processor_runtime']['max_peak_gpu_memory_bytes'] / (1024 ** 3):.2f}",
                )
            )
            + " |"
        )
    return lines


def _diagnostic_lines(scores: Sequence[Mapping[str, Any]]) -> list[str]:
    lines: list[str] = []
    for score in scores:
        condition_id = score["condition"]["condition_id"]
        layouts = {
            key: f"{value['exact_count']}/{value['denominator']}"
            for key, value in score["by_layout"].items()
        }
        doors = {
            key: f"{value['exact_count']}/{value['denominator']}"
            for key, value in score["by_door_joint_state"].items()
        }
        lines.extend(
            [
                f"### `{condition_id}`",
                "",
                f"- 联合预测分布：`{canonical_json_text(score['prediction_distribution'])}`",
                f"- parse errors：`{canonical_json_text(score['parse_errors'])}`",
                f"- 各 layout full exact：`{canonical_json_text(layouts)}`",
                f"- CC/CO/OC/OO full exact：`{canonical_json_text(doors)}`",
                f"- confusion matrices：`{canonical_json_text(score['confusion_matrices'])}`",
                "",
            ]
        )
    return lines


def _ranking_table(ranking: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "| rank | 条件 | full | door joint | worst field | CF strict | visual tokens | prompt bytes |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ranking:
        values = row["ranking_values"]
        lines.append(
            "| "
            + " | ".join(
                (
                    str(row["rank"]),
                    row["condition_id"],
                    str(values["full_state_exact_count"]),
                    str(values["door_joint_exact_count"]),
                    str(values["worst_field_correct_count"]),
                    str(values["door_counterfactual_strict_count"]),
                    f"{values['mean_visual_token_count']:.1f}",
                    str(values["prompt_utf8_bytes"]),
                )
            )
            + " |"
        )
    return lines


def _counterfactual_lines(score: Mapping[str, Any]) -> list[str]:
    result = []
    for door in ("red_door", "blue_door"):
        row = score["counterfactual"][door]
        result.append(
            f"- `{door}`：strict {row['strict_pairs']}/{row['eligible_pairs']}，"
            f"目标门正确翻转 {row['target_flip_correct_pairs']}/{row['eligible_pairs']}，"
            f"非目标字段保持 {row['nontarget_invariant_pairs']}/{row['eligible_pairs']}。"
        )
    return result


def build_report(run_root: Path) -> str:
    selection = read_json(run_root / "selection" / "scores.json")
    confirmation = read_json(run_root / "confirmation" / "scores.json")
    summary = read_json(run_root / "summary.json")
    preflight = read_json(run_root / "preflight.json")
    attestation = read_json(run_root / "selection" / "attestation.json")

    selection_scores = selection["scores"]
    confirmation_scores = confirmation["scores"]
    selection_diag = selection["selection_diagnostics"]
    comparison = confirmation["comparison"]
    processor = preflight["processor_manipulation"]
    low = processor["profiles"]["r448__legacy"]["telemetry"]
    high = processor["profiles"]["r896__legacy"]["telemetry"]
    lines = [
        "# Qwen3.5-9B Switch-Door 单帧状态感知因子实验报告",
        "",
        "## 1. 本实验回答什么",
        "",
        "本实验只回答一个小问题：在不训练 Qwen3.5-9B、关闭 thinking、只给一张当前状态图时，",
        "哪一种“分辨率 × 门的画法 × 提示词”组合最有利于模型正确读出 agent 所在开关以及两扇门的开关状态。",
        "",
        "本实验不检验动态变化、隐藏规则、LoRA、JEPA、视频理解或 ARC-AGI-3 总体能力。",
        "",
        "## 2. 冻结协议与执行量",
        "",
        f"- protocol：`{summary['protocol_id']}`",
        f"- dataset：`{summary['dataset_id']}`",
        "- 模型：`Qwen/Qwen3.5-9B`，固定 revision，BF16，无量化、无 adapter。",
        "- 解码：thinking-off、greedy、每题全新上下文、零语义 retry。",
        "- Selection：3 个布局 × 每布局 12 个完整状态 × 8 个条件 = 288 次。",
        f"- Confirmation：3 个新布局 × {len(summary['confirmation_conditions'])} 个不重复条件 × 12 个状态"
        f" = {summary['confirmation_scored_requests']} 次。",
        f"- 总计：{summary['total_scored_requests']} 次计分调用。",
        "- 没有准确率或解析率硬门；所有条件均按预注册流程完成。",
        "",
        "## 3. 数据与可解性检查",
        "",
        "- Selection 与 Confirmation 各有 3 个完全不同的 layout hash。",
        "- 每个布局完整覆盖 `agent ∈ {red, blue, none} × red door ∈ {open, closed} × blue door ∈ {open, closed}`。",
        "- 12 个联合标签在每个 split 中各出现 3 次。",
        "- 标签由符号状态生成；公开 manifest 与图片文件名不包含答案。",
        "- 每张 PNG 仅有 IHDR/IDAT/IEND，无文本、EXIF 或答案 metadata。",
        f"- 像素 oracle：Selection {preflight['data_audit']['pixel_audits']['selection']['pixel_oracle_passes']}/144，"
        f"Confirmation {preflight['data_audit']['pixel_audits']['confirmation']['pixel_oracle_passes']}/144。",
        "- 最终 PNG 与冻结符号 renderer 逐像素一致：两个 split 均 144/144；"
        "门区域检查均 288/288，被覆盖开关 halo 检查均 96/96。",
        "- 只翻一扇门时，改变的像素被验证为只落在对应门格；renderer 变化只落在两扇门格。",
        "",
        "## 4. Processor 操作检查",
        "",
        f"- 448 输入：`image_grid_thw={low['image_grid_thw']}`，视觉 token={low['visual_token_count']}。",
        f"- 896 输入：`image_grid_thw={high['image_grid_thw']}`，视觉 token={high['visual_token_count']}。",
        f"- 896/448 视觉 token 比例：{processor['visual_token_ratio_896_over_448']:.2f}。",
        "- 两种输入没有被 Processor 压成同一个视觉网格；因此分辨率因素确实被施加。",
        "",
        "## 5. Selection：全部 8 个条件",
        "",
        *_score_table(selection_scores),
        "",
        "预注册排序结果：",
        "",
        *_ranking_table(selection["ranking"]),
        "",
        f"Top-1 与 Top-2 的 full exact 差：{selection_diag['top1_minus_top2_exact_cases']} 题；"
        f"小差距={selection_diag['small_margin']}，layout 方向反转={selection_diag['layout_reversal']}。",
        f"Selection 解释：`{selection_diag['selection_interpretation']}`。",
        "",
        "Selection 是选方案的数据，不能与 Confirmation 合并成一个“最终准确率”。",
        "",
        "### Selection 完整错误诊断",
        "",
        *_diagnostic_lines(selection_scores),
        "## 6. 描述性因子效应",
        "",
    ]
    effects = selection["factorial_effects"]
    for name, value in effects["main_effects"].items():
        lines.append(f"- `{name}`：{value:+.3f} 绝对准确率。")
    for name, value in effects["two_factor_interactions"].items():
        lines.append(f"- `{name}`：{value:+.3f}。")
    lines.extend(
        [
            "",
            "这些数值只用于工程诊断；独立 layout 只有 3 个，不做显著性或广泛泛化主张。",
            "",
            "## 7. 新布局 Confirmation",
            "",
            f"冻结的 Confirmation 条件：`{', '.join(attestation['confirmation_condition_ids'])}`。",
            "",
            *_score_table(confirmation_scores),
            "",
            "相对原始 baseline 的逐布局比较：",
            "",
        ]
    )
    for condition_id, row in comparison["paired_against_baseline"].items():
        lines.append(
            f"- `{condition_id}`：full exact 差 {row['exact_count_difference_vs_baseline']:+d} 题，"
            f"door joint 差 {row['door_joint_count_difference_vs_baseline']:+d} 题，"
            f"逐 layout 差={row['layout_exact_count_differences']}，"
            f"方向反转={row['layout_reversal']}。"
        )
    lines.extend(
        [
            "",
            f"Confirmation 解释：`{comparison['interpretation']}`。",
            "",
            "不会因为 Confirmation 表现差而补选、替换条件、改 prompt 或重跑。",
            "",
            "## 8. 反事实与预测塌缩诊断",
            "",
        ]
    )
    for score in confirmation_scores:
        lines.append(f"### {score['condition']['condition_id']}")
        lines.append("")
        lines.extend(_counterfactual_lines(score))
        lines.append(
            "- 联合预测分布：`"
            + canonical_json_text(score["prediction_distribution"])
            + "`"
        )
        lines.append(
            "- parse errors：`"
            + canonical_json_text(score["parse_errors"])
            + "`"
        )
        lines.append(
            "- 各 layout：`"
            + canonical_json_text(score["by_layout"])
            + "`"
        )
        lines.append(
            "- CC/CO/OC/OO：`"
            + canonical_json_text(score["by_door_joint_state"])
            + "`"
        )
        lines.append(
            "- confusion matrices：`"
            + canonical_json_text(score["confusion_matrices"])
            + "`"
        )
        lines.append("")
    lines.extend(
        [
            "## 9. 结论边界与下一步",
            "",
            f"当前机器可读结论是：`{comparison['interpretation']}`。",
            "",
            "- 若某个非 baseline 条件在新布局上稳定占优，可把它冻结为后续 before/action/after 动态实验的输入表示。",
            "- 若差距只有 1–2 题或不同 layout 方向相反，结论就是“当前轻量样本不能区分”，不强行宣布冠军。",
            "- 即便这里表现很好，也只证明静态状态读取更可靠；后续仍需单独验证动态变化和隐藏规则归纳。",
            "- 本轮没有训练，因此不能据此判断 LoRA；没有 JEPA，因此不能据此判断 JEPA 是否有用。",
            "",
            "## 10. 可审计性",
            "",
            f"- Selection prediction SHA-256：`{attestation['selection_predictions_sha256']}`",
            f"- Selection schedule SHA-256：`{attestation['selection_schedule_sha256']}`",
            f"- Dataset manifest SHA-256：`{attestation['dataset_manifest_sha256']}`",
            f"- Artifact manifest SHA-256：`{attestation['artifact_manifest_sha256']}`",
            f"- Confirmation schedule SHA-256：`{sha256_file(run_root / 'confirmation' / 'schedule.jsonl')}`",
            f"- Confirmation predictions SHA-256：`{sha256_file(run_root / 'confirmation' / 'predictions.jsonl')}`",
            f"- Confirmation scores SHA-256：`{sha256_file(run_root / 'confirmation' / 'scores.json')}`",
            f"- Runtime fingerprint：`{preflight['backend_environment']['runtime_fingerprint_sha256']}`",
            "- 原始输出、逐请求 processor telemetry、延迟与显存均保存在 run 目录。",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(run_root: Path) -> Path:
    report_path = run_root / "report.md"
    text = build_report(run_root)
    if report_path.exists():
        if report_path.read_text(encoding="utf-8") != text:
            raise ValueError("existing immutable report differs")
        return report_path
    atomic_write_text(report_path, text)
    return report_path
