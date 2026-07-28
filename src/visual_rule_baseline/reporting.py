"""Deterministic recipe selection and compact result reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .scoring import (
    RulePanelScore,
    score_primary_contrast,
    score_rule_panel,
)


def select_lora_recipe(
    *,
    candidates: Sequence[Mapping[str, Any]],
    label_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Select one rank/lr/epoch tuple using only the registered dev ordering."""

    if not candidates:
        raise ValueError("LoRA candidate list is empty")
    scored: list[dict[str, Any]] = []
    identities: set[tuple[int, float, int]] = set()
    for candidate in candidates:
        identity = (
            int(candidate["rank"]),
            float(candidate["learning_rate"]),
            int(candidate["epoch"]),
        )
        if identity in identities:
            raise ValueError(f"duplicate LoRA candidate: {identity}")
        identities.add(identity)
        rows = candidate.get("prediction_rows")
        if not isinstance(rows, Sequence):
            raise ValueError("candidate prediction_rows must be loaded rows")
        score = score_rule_panel(
            prediction_rows=rows,
            label_rows=label_rows,
        )
        worst_field = min(
            score.switch_mapping_accuracy,
            score.door_response_accuracy,
        )
        scored.append(
            {
                "run_id": str(candidate["run_id"]),
                "rank": identity[0],
                "learning_rate": identity[1],
                "epoch": identity[2],
                "rule_exact": score.rule_exact,
                "worst_field_accuracy": worst_field,
                "parse_rate": score.parse_rate,
            }
        )
    ranked = sorted(
        scored,
        key=lambda row: (
            -row["rule_exact"],
            -row["worst_field_accuracy"],
            -row["parse_rate"],
            row["epoch"],
            row["rank"],
            row["learning_rate"],
            row["run_id"],
        ),
    )
    return {
        "selection_split": "dev",
        "selection_used_final": False,
        "selection_order": [
            "dev_rule_exact_desc",
            "dev_worst_field_accuracy_desc",
            "dev_parse_rate_desc",
            "earlier_epoch",
            "lower_rank",
            "lower_learning_rate",
        ],
        "selected": ranked[0],
        "ranked_candidates": ranked,
    }


def primary_result(
    *,
    config: Mapping[str, Any],
    bare_rows: Sequence[Mapping[str, Any]],
    lora_rows_by_seed: Mapping[Any, Sequence[Mapping[str, Any]]],
    label_rows: Sequence[Mapping[str, Any]],
    private_rows: Sequence[Mapping[str, Any]] | None = None,
    private_evaluator: Any | None = None,
) -> dict[str, Any]:
    analysis = config["analysis"]
    result = score_primary_contrast(
        bare_rows=bare_rows,
        lora_rows_by_seed=lora_rows_by_seed,
        label_rows=label_rows,
        bootstrap_seed=int(config["data"]["seeds"]["bootstrap"]),
        iterations=int(analysis["bootstrap_iterations"]),
        confidence_level=float(analysis["confidence_level"]),
        expected_denominator=int(
            config["data"]["splits"]["final_combined_ood"]["episodes"]
        ),
        private_rows=private_rows,
        private_evaluator=private_evaluator,
    )
    rule = analysis["interpretation_rule_not_execution_gate"]
    per_seed = result["per_seed"]
    positive_seeds = sum(item["delta"] > 0 for item in per_seed.values())
    bootstrap = result["paired_bootstrap"]
    numeric_criteria = {
        "minimum_mean_primary_gain": (
            bootstrap["observed_delta"] >= rule["minimum_mean_primary_gain"]
        ),
        "paired_interval_lower_bound_positive": (
            bootstrap["lower"]
            > rule["paired_interval_lower_bound_must_exceed"]
        ),
        "minimum_positive_lora_seeds": (
            positive_seeds >= rule["minimum_positive_lora_seeds"]
        ),
    }
    result["interpretation"] = {
        "numeric_criteria": numeric_criteria,
        "numeric_criteria_all_met": all(numeric_criteria.values()),
        "automatic_claim": rule["automatic_claim"],
        "automatic_claim_supported": all(numeric_criteria.values()),
        "diagnostics_are_descriptive_not_binary_gates": True,
        "automatic_causal_rule_use_claim_allowed": False,
        "note": (
            "Controls, rule-use, and functional checks must be reported using "
            "their preregistered directional interpretations, but they do not "
            "create an automatic causal-rule-use verdict and never stop "
            "execution."
        ),
    }
    return result


def panel_markdown(title: str, score: RulePanelScore) -> str:
    lines = [
        f"# {title}",
        "",
        f"- denominator: {score.denominator}",
        f"- parse rate: {score.parse_rate:.4f}",
        f"- rule exact: {score.rule_exact:.4f}",
        f"- switch_mapping accuracy: {score.switch_mapping_accuracy:.4f}",
        f"- door_response accuracy: {score.door_response_accuracy:.4f}",
        "",
        "## Prediction distribution",
        "",
        "```json",
        json.dumps(
            score.prediction_distribution,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        "```",
        "",
        "## Confusion matrix",
        "",
        "```json",
        json.dumps(
            score.confusion_matrix,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        "```",
        "",
    ]
    return "\n".join(lines)


def write_json(path: str | Path, value: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
