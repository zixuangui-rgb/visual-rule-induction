from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .common import ContractError, read_json, read_jsonl, sha256_file, write_json
from .config import (
    ARMS,
    CONFIRMATION_STRATA,
    PROTOCOL_ID,
    RULE_IDS,
    load_config,
    scientific_config_sha256,
)


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ContractError("cannot average an empty sequence")
    return sum(values) / len(values)


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _argmax(scores: Mapping[str, float]) -> str:
    return max(sorted(scores), key=lambda key: scores[key])


def _verified_report(
    report_path: str | Path,
    *,
    config: Mapping[str, Any],
    split: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = Path(report_path)
    report = read_json(path)
    if (
        report.get("protocol_id") != PROTOCOL_ID
        or report.get("stage") != "rule_eval"
        or report.get("split") != split
        or report.get("scientific_config_sha256") != scientific_config_sha256(config)
        or report.get("performance_gate") is not None
    ):
        raise ContractError("rule report identity differs")
    arm, seed = report.get("arm"), report.get("seed")
    if (
        arm not in ARMS
        or seed not in config["alignment_training"]["paired_training_seeds"]
    ):
        raise ContractError("rule report arm/seed differs")
    records_path = path.parent / "records.jsonl"
    if report.get("records_sha256") != sha256_file(records_path):
        raise ContractError("rule records differ from report")
    records = read_jsonl(records_path)
    expected_records = int(config["data"]["root_counts"][split]) * 4
    expected_alignment_examples = (
        int(config["data"]["root_counts"]["train"])
        * int(config["data"]["rules_per_root"])
        * sum(config["data"]["alignment_examples_per_episode"].values())
    )
    expected_rule_examples = int(config["data"]["root_counts"]["train"]) * int(
        config["data"]["rules_per_root"]
    )
    expected_alignment_steps = (
        expected_alignment_examples * int(config["alignment_training"]["epochs"])
    ) // int(config["alignment_training"]["global_effective_batch_size"])
    expected_rule_steps = (
        expected_rule_examples * int(config["rule_sft"]["epochs"])
    ) // int(config["rule_sft"]["global_effective_batch_size"])
    if (
        report.get("records") != len(records)
        or len(records) != expected_records
        or report.get("roots") != int(config["data"]["root_counts"][split])
        or report.get("alignment_examples") != expected_alignment_examples
        or report.get("rule_examples") != expected_rule_examples
        or report.get("alignment_optimizer_steps") != expected_alignment_steps
        or report.get("rule_optimizer_steps") != expected_rule_steps
        or not isinstance(report.get("alignment_target_token_presentations"), int)
        or report["alignment_target_token_presentations"] <= 0
        or not isinstance(report.get("rule_target_token_presentations"), int)
        or report["rule_target_token_presentations"] <= 0
    ):
        raise ContractError("rule report denominator differs")
    identities: set[tuple[str, str, str]] = set()
    for row in records:
        if (
            row.get("protocol_id") != PROTOCOL_ID
            or row.get("stage") != "rule_eval"
            or row.get("arm") != arm
            or row.get("seed") != seed
            or row.get("split") != split
            or row.get("gold_rule_id") not in RULE_IDS
            or row.get("predicted_rule_id") not in RULE_IDS
            or row.get("stratum") not in CONFIRMATION_STRATA
        ):
            raise ContractError("rule record metadata differs")
        scores = row.get("candidate_scores")
        if (
            not isinstance(scores, Mapping)
            or set(scores) != set(RULE_IDS)
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in scores.values()
            )
            or row.get("predicted_rule_id")
            != _argmax({key: float(value) for key, value in scores.items()})
        ):
            raise ContractError("rule candidate score or argmax differs")
        gold, predicted = str(row["gold_rule_id"]), str(row["predicted_rule_id"])
        expected_full = gold == predicted
        expected_mapping = (gold in {"C0", "C1"}) == (predicted in {"C0", "C1"})
        expected_response = (gold in {"C0", "C2"}) == (predicted in {"C0", "C2"})
        if (
            row.get("full_rule_exact") is not expected_full
            or row.get("switch_mapping_exact") is not expected_mapping
            or row.get("door_response_exact") is not expected_response
        ):
            raise ContractError("rule record exact fields differ")
        identity = (str(row.get("sample_id")), str(row.get("root_id")), gold)
        if identity in identities:
            raise ContractError("rule record identity is duplicated")
        identities.add(identity)
    for field in ("full_rule_exact", "switch_mapping_exact", "door_response_exact"):
        recomputed = _mean([float(bool(row[field])) for row in records])
        if abs(float(report[field]) - recomputed) > 1e-12:
            raise ContractError(f"report {field} differs from records")
    return report, records


def _root_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    roots: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in records:
        root = roots.setdefault(str(row["root_id"]), {})
        rule = str(row["gold_rule_id"])
        if rule in root:
            raise ContractError("root contains a duplicated rule")
        root[rule] = row
    result: dict[str, dict[str, float]] = {}
    edges = (("C0", "C2"), ("C1", "C3"), ("C0", "C1"), ("C2", "C3"))
    for root_id, quartet in roots.items():
        if set(quartet) != set(RULE_IDS):
            raise ContractError("root lacks a complete rule quartet")
        result[root_id] = {
            "edge_exact": _mean(
                [
                    float(
                        bool(quartet[left]["full_rule_exact"])
                        and bool(quartet[right]["full_rule_exact"])
                    )
                    for left, right in edges
                ]
            ),
            "full_rule_exact": _mean(
                [float(bool(quartet[rule]["full_rule_exact"])) for rule in RULE_IDS]
            ),
            "switch_mapping_exact": _mean(
                [
                    float(bool(quartet[rule]["switch_mapping_exact"]))
                    for rule in RULE_IDS
                ]
            ),
            "door_response_exact": _mean(
                [float(bool(quartet[rule]["door_response_exact"])) for rule in RULE_IDS]
            ),
        }
    return result


def summarize_rule_reports(
    report_paths: Sequence[str | Path],
    *,
    config_path: str | Path,
    output_path: str | Path,
    split: str = "confirmation",
) -> dict[str, Any]:
    config = load_config(config_path)
    seeds = tuple(config["alignment_training"]["paired_training_seeds"])
    if split != "confirmation":
        raise ContractError("formal paired summary is reserved for confirmation")
    expected_cells = {(arm, seed) for arm in ARMS for seed in seeds}
    cells: dict[tuple[str, int], tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for path in report_paths:
        report, records = _verified_report(path, config=config, split=split)
        key = (str(report["arm"]), int(report["seed"]))
        if key in cells:
            raise ContractError("duplicate arm/seed report")
        cells[key] = report, records
    if set(cells) != expected_cells:
        raise ContractError("summary requires the complete two-arm by three-seed grid")

    panel_identity: set[tuple[str, str, str]] | None = None
    root_strata: dict[str, str] | None = None
    common_data: str | None = None
    common_latent: str | None = None
    root_values: dict[tuple[str, int], dict[str, dict[str, float]]] = {}
    for key, (report, records) in cells.items():
        identity = {
            (str(row["sample_id"]), str(row["root_id"]), str(row["gold_rule_id"]))
            for row in records
        }
        cell_root_strata: dict[str, str] = {}
        for row in records:
            root_id = str(row["root_id"])
            stratum = str(row["stratum"])
            previous = cell_root_strata.setdefault(root_id, stratum)
            if previous != stratum:
                raise ContractError("one root crosses confirmation strata")
        if panel_identity is None:
            panel_identity = identity
            root_strata = cell_root_strata
            common_data = str(report["data_receipt_sha256"])
            common_latent = str(report["latent_identity"])
        elif identity != panel_identity:
            raise ContractError("arm/seed reports do not use the same paired panel")
        elif cell_root_strata != root_strata:
            raise ContractError("arm/seed reports disagree on root strata")
        if (
            report["data_receipt_sha256"] != common_data
            or report["latent_identity"] != common_latent
        ):
            raise ContractError("arm/seed input artifact identity differs")
        root_values[key] = _root_metrics(records)

    for seed in seeds:
        narrow = cells[("narrow_continue", seed)][0]
        broad = cells[("broad_alignment", seed)][0]
        for field in (
            "initial_projector_sha256",
            "alignment_schedule_sha256",
            "rule_schedule_sha256",
            "alignment_examples",
            "alignment_optimizer_steps",
            "rule_examples",
            "rule_optimizer_steps",
            "rule_target_token_presentations",
            "alignment_prompt_sha256",
            "rule_prompt_sha256",
        ):
            if narrow.get(field) != broad.get(field):
                raise ContractError(f"paired arms differ for {field} at seed {seed}")

    roots = sorted(root_values[(ARMS[0], seeds[0])])
    expected_root_count = int(config["data"]["root_counts"][split])
    if len(roots) != expected_root_count:
        raise ContractError("root-level denominator differs")
    for value in root_values.values():
        if set(value) != set(roots):
            raise ContractError("root set differs across arm/seed cells")
    if root_strata is None or set(root_strata) != set(roots):
        raise ContractError("root-stratum panel is incomplete")
    observed_strata = Counter(root_strata.values())
    expected_strata = {
        name: int(config["data"]["confirmation_strata"][name])
        for name in CONFIRMATION_STRATA
    }
    if dict(observed_strata) != expected_strata:
        raise ContractError("confirmation stratum denominator differs")

    metrics = (
        "edge_exact",
        "full_rule_exact",
        "switch_mapping_exact",
        "door_response_exact",
    )
    per_root_arm: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for root_id in roots:
            per_root_arm[arm][root_id] = {
                metric: _mean(
                    [root_values[(arm, seed)][root_id][metric] for seed in seeds]
                )
                for metric in metrics
            }
    differences = {
        metric: [
            per_root_arm["broad_alignment"][root_id][metric]
            - per_root_arm["narrow_continue"][root_id][metric]
            for root_id in roots
        ]
        for metric in metrics
    }
    resamples = int(config["evaluation"]["bootstrap_resamples"])
    rng = random.Random(int(config["evaluation"]["bootstrap_seed"]))
    bootstrap: dict[str, list[float]] = {metric: [] for metric in metrics}
    for _ in range(resamples):
        selected = [rng.randrange(len(roots)) for _ in roots]
        for metric in metrics:
            bootstrap[metric].append(
                _mean([differences[metric][index] for index in selected])
            )
    contrasts = {
        metric: {
            "broad_minus_narrow": _mean(differences[metric]),
            "ci95": [
                _quantile(bootstrap[metric], 0.025),
                _quantile(bootstrap[metric], 0.975),
            ],
        }
        for metric in metrics
    }
    per_seed_metrics = {
        str(seed): {
            arm: {
                metric: _mean(
                    [root_values[(arm, seed)][root_id][metric] for root_id in roots]
                )
                for metric in metrics
            }
            for arm in ARMS
        }
        for seed in seeds
    }
    stratum_metrics: dict[str, Any] = {}
    for stratum_index, stratum in enumerate(CONFIRMATION_STRATA):
        stratum_roots = [
            root_id for root_id in roots if root_strata[root_id] == stratum
        ]
        primary_differences = [
            per_root_arm["broad_alignment"][root_id]["edge_exact"]
            - per_root_arm["narrow_continue"][root_id]["edge_exact"]
            for root_id in stratum_roots
        ]
        stratum_rng = random.Random(
            int(config["evaluation"]["bootstrap_seed"]) + stratum_index + 1
        )
        primary_bootstrap = [
            _mean(
                [
                    primary_differences[stratum_rng.randrange(len(stratum_roots))]
                    for _ in stratum_roots
                ]
            )
            for _ in range(resamples)
        ]
        stratum_metrics[stratum] = {
            "roots": len(stratum_roots),
            "arm_metrics": {
                arm: {
                    metric: _mean(
                        [
                            per_root_arm[arm][root_id][metric]
                            for root_id in stratum_roots
                        ]
                    )
                    for metric in metrics
                }
                for arm in ARMS
            },
            "primary_broad_minus_narrow": _mean(primary_differences),
            "primary_ci95": [
                _quantile(primary_bootstrap, 0.025),
                _quantile(primary_bootstrap, 0.975),
            ],
        }
    summary = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "split": split,
        "independent_unit": "root",
        "roots": len(roots),
        "technical_training_seeds": list(seeds),
        "arm_metrics": {
            arm: {
                metric: _mean([per_root_arm[arm][root_id][metric] for root_id in roots])
                for metric in metrics
            }
            for arm in ARMS
        },
        "per_seed_metrics": per_seed_metrics,
        "stratum_metrics": stratum_metrics,
        "alignment_target_token_presentations": {
            f"{arm}:{seed}": cells[(arm, seed)][0][
                "alignment_target_token_presentations"
            ]
            for arm in ARMS
            for seed in seeds
        },
        "primary": contrasts["edge_exact"],
        "secondary_contrasts": {
            metric: contrasts[metric] for metric in metrics if metric != "edge_exact"
        },
        "paired_root_direction": {
            "broad_better": sum(value > 0 for value in differences["edge_exact"]),
            "equal": sum(value == 0 for value in differences["edge_exact"]),
            "narrow_better": sum(value < 0 for value in differences["edge_exact"]),
        },
        "prediction_distribution": {
            f"{arm}:{seed}": dict(
                sorted(
                    Counter(
                        row["predicted_rule_id"] for row in cells[(arm, seed)][1]
                    ).items()
                )
            )
            for arm in ARMS
            for seed in seeds
        },
        "bootstrap": {
            "resamples": resamples,
            "seed": int(config["evaluation"]["bootstrap_seed"]),
        },
        "performance_gate": None,
    }
    write_json(output_path, summary)
    return summary
