from __future__ import annotations

from pathlib import Path
import math
import random
from typing import Any, Mapping, Sequence

from .common import (
    ContractError,
    checkpoint_artifact_sha256,
    read_json,
    sha256_file,
    write_json,
)
from .config import load_config


def validate_frozen_selection(
    value: Mapping[str, Any], config: Mapping[str, Any] | None = None
) -> Mapping[str, Any]:
    """Validate that a confirmation run uses the complete dev-selection output."""

    cfg = load_config() if config is None else config
    selected = value.get("selected")
    ranked = value.get("ranked_candidates")
    if (
        value.get("schema_version") != 1
        or value.get("protocol_id") != cfg["protocol_id"]
        or value.get("selection_split") != "dev"
        or value.get("selection_condition") != "full_history"
        or value.get("registered_rule") != cfg["training"]["selection_rule"]
        or value.get("confirmation_read") is not False
        or value.get("performance_gate") is not None
        or not isinstance(value.get("input_artifact_identity"), str)
        or len(value["input_artifact_identity"]) != 64
        or not isinstance(selected, Mapping)
        or not isinstance(ranked, list)
        or len(ranked) != 6
        or not ranked
        or ranked[0] != selected
    ):
        raise ContractError("selection record is invalid or incomplete")
    expected = {
        (recipe, int(epoch))
        for recipe in cfg["training"]["stage_b_rule_sft"]["recipes"]
        for epoch in cfg["training"]["stage_b_rule_sft"]["candidate_epochs"]
    }
    try:
        actual = {(str(row["recipe"]), int(row["epoch"])) for row in ranked}
        metrics_finite = all(
            math.isfinite(float(row["root_macro_single_factor_edge_exact"]))
            and math.isfinite(float(row["root_macro_full_rule_exact"]))
            for row in ranked
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("selection candidates are malformed") from exc
    if actual != expected or not metrics_finite:
        raise ContractError("selection candidates are incomplete or non-finite")
    expected_ranking = sorted(
        ranked,
        key=lambda row: (
            -float(row["root_macro_single_factor_edge_exact"]),
            -float(row["root_macro_full_rule_exact"]),
            0 if row["recipe"] == "projector_only" else 1,
            int(row["epoch"]),
        ),
    )
    if ranked != expected_ranking:
        raise ContractError("selection ranking does not follow the registered rule")
    return selected


def select_development_checkpoint(
    report_paths: Sequence[str | Path],
    *,
    output_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Apply the registered J6 development-selection rule.

    Each report must be a full-history rule report from the same dev split.  The
    checkpoint's training metadata supplies the epoch.  Confirmation reports
    are deliberately rejected here.
    """

    config = load_config(config_path)
    if not report_paths:
        raise ContractError("development selection needs at least one report")
    candidates: list[dict[str, Any]] = []
    identities: set[tuple[str, str]] = set()
    root_sets: set[frozenset[str]] = set()
    for raw_path in report_paths:
        path = Path(raw_path)
        report = read_json(path)
        if (
            report.get("protocol_id") != config["protocol_id"]
            or report.get("split") != "dev"
            or report.get("condition") != "full_history"
        ):
            raise ContractError(
                f"selection accepts only J6 dev/full_history reports: {path}"
            )
        recipe = str(report.get("recipe"))
        if recipe not in config["training"]["stage_b_rule_sft"]["recipes"]:
            raise ContractError(f"unregistered recipe in {path}")
        checkpoint = Path(str(report.get("checkpoint_dir")))
        metadata = read_json(checkpoint / "training_meta.json")
        if (
            metadata.get("protocol_id") != config["protocol_id"]
            or metadata.get("stage") != "stage_b"
            or metadata.get("recipe") != recipe
            or metadata.get("splits") != ["train"]
            or metadata.get("seed") != config["training"]["selection_seed"]
            or metadata.get("training_examples")
            != config["data"]["rule_sft_episode_counts"]["train"]
            or metadata.get("global_effective_batch")
            != config["training"]["stage_b_rule_sft"]["global_effective_batch"]
            or metadata.get("trajectory_horizon_epochs")
            != config["training"]["stage_b_rule_sft"]["trajectory_horizon_epochs"]
            or not isinstance(metadata.get("input_artifact_identity"), str)
            or not isinstance(metadata.get("trajectory_run_id"), str)
            or not isinstance(metadata.get("initialized_from_projector_sha256"), str)
        ):
            raise ContractError(f"training metadata differs for {path}")
        epoch = int(metadata.get("epochs", -1))
        if epoch not in config["training"]["stage_b_rule_sft"]["candidate_epochs"]:
            raise ContractError(f"unregistered epoch in {path}")
        if report.get("roots") != config["data"]["rule_sft_root_counts"]["dev"] or report.get(
            "samples"
        ) != config["data"]["rule_sft_episode_counts"]["dev"]:
            raise ContractError(f"development report has an incomplete denominator: {path}")
        root_values = report.get("root_values")
        expected_root_count = int(config["data"]["rule_sft_root_counts"]["dev"])
        if not isinstance(root_values, Mapping) or len(root_values) != expected_root_count:
            raise ContractError(f"development report lacks root values: {path}")
        for value in root_values.values():
            if (
                not isinstance(value, Mapping)
                or set(value) != {"edge_exact", "full_rule_exact"}
                or any(
                    not math.isfinite(float(value[key]))
                    or not 0.0 <= float(value[key]) <= 1.0
                    for key in ("edge_exact", "full_rule_exact")
                )
            ):
                raise ContractError(f"development root values are invalid: {path}")
        if (
            report.get("training_seed") != metadata.get("seed")
            or report.get("training_epoch") != metadata.get("epochs")
            or report.get("training_splits") != metadata.get("splits")
            or report.get("input_artifact_identity")
            != metadata.get("input_artifact_identity")
        ):
            raise ContractError(f"development report/checkpoint metadata differs: {path}")
        root_sets.add(frozenset(str(root_id) for root_id in root_values))
        if report.get("checkpoint_projector_sha256") != sha256_file(
            checkpoint / "projector.pt"
        ):
            raise ContractError(f"development report/checkpoint identity differs: {path}")
        if recipe == "projector_plus_lora" and not (checkpoint / "lora").is_dir():
            raise ContractError(f"development LoRA checkpoint is missing: {path}")
        if report.get("checkpoint_artifact_sha256") != checkpoint_artifact_sha256(
            checkpoint
        ):
            raise ContractError(f"development checkpoint artifact differs: {path}")
        identity = (recipe, str(checkpoint.resolve()))
        if identity in identities:
            raise ContractError("duplicate development checkpoint report")
        identities.add(identity)
        edge = sum(float(value["edge_exact"]) for value in root_values.values()) / len(
            root_values
        )
        full = sum(
            float(value["full_rule_exact"]) for value in root_values.values()
        ) / len(root_values)
        if not math.isclose(
            edge,
            float(report["root_macro_single_factor_edge_exact"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ) or not math.isclose(
            full,
            float(report["root_macro_full_rule_exact"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ContractError(f"development aggregate does not match root values: {path}")
        if not math.isfinite(edge) or not math.isfinite(full):
            raise ContractError(f"development report contains non-finite metrics: {path}")
        candidates.append(
            {
                "recipe": recipe,
                "epoch": epoch,
                "checkpoint_dir": str(checkpoint),
                "report_path": str(path),
                "root_macro_single_factor_edge_exact": edge,
                "root_macro_full_rule_exact": full,
            }
        )
    expected_candidates = {
        (recipe, int(epoch))
        for recipe in config["training"]["stage_b_rule_sft"]["recipes"]
        for epoch in config["training"]["stage_b_rule_sft"]["candidate_epochs"]
    }
    if {(row["recipe"], row["epoch"]) for row in candidates} != expected_candidates:
        raise ContractError("development selection requires all six registered candidates")
    if len(root_sets) != 1:
        raise ContractError("development reports do not cover the same root set")
    alignment_hashes = {
        read_json(Path(row["checkpoint_dir"]) / "training_meta.json").get(
            "initialized_from_projector_sha256"
        )
        for row in candidates
    }
    if len(alignment_hashes) != 1:
        raise ContractError("development recipes did not share one Stage A projector")
    input_identities = {
        read_json(Path(row["checkpoint_dir"]) / "training_meta.json").get(
            "input_artifact_identity"
        )
        for row in candidates
    }
    if len(input_identities) != 1:
        raise ContractError("development candidates used different data or latent artifacts")
    trajectory_ids: dict[str, set[str]] = {
        recipe: set() for recipe in config["training"]["stage_b_rule_sft"]["recipes"]
    }
    for row in candidates:
        trajectory_ids[row["recipe"]].add(
            str(
                read_json(Path(row["checkpoint_dir"]) / "training_meta.json").get(
                    "trajectory_run_id"
                )
            )
        )
    if any(len(values) != 1 for values in trajectory_ids.values()):
        raise ContractError("each development recipe must come from one training trajectory")
    candidates.sort(
        key=lambda row: (
            -row["root_macro_single_factor_edge_exact"],
            -row["root_macro_full_rule_exact"],
            0 if row["recipe"] == "projector_only" else 1,
            row["epoch"],
        )
    )
    result = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "selection_split": "dev",
        "selection_condition": "full_history",
        "registered_rule": config["training"]["selection_rule"],
        "selected": candidates[0],
        "ranked_candidates": candidates,
        "input_artifact_identity": next(iter(input_identities)),
        "confirmation_read": False,
        "performance_gate": None,
    }
    if output_path is not None:
        write_json(output_path, result)
    return result


def compare_reports(
    left_path: str | Path,
    right_path: str | Path,
    *,
    metric: str,
    output_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    from .scoring import paired_root_bootstrap_difference

    config = load_config(config_path)
    left = read_json(left_path)
    right = read_json(right_path)
    for report in (left, right):
        if report.get("protocol_id") != config["protocol_id"]:
            raise ContractError("comparison report belongs to another protocol")
    paired_identity_fields = (
        "split",
        "recipe",
        "training_seed",
        "training_epoch",
        "training_splits",
        "checkpoint_dir",
        "checkpoint_projector_sha256",
        "checkpoint_artifact_sha256",
        "input_artifact_identity",
    )
    if any(left.get(field) != right.get(field) for field in paired_identity_fields):
        raise ContractError("paired reports do not share one evaluation checkpoint")
    evaluation = config["evaluation"]
    result = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "contrast": f"{left.get('condition')} - {right.get('condition')}",
        "metric": metric,
        **paired_root_bootstrap_difference(
            left,
            right,
            metric=metric,
            resamples=int(evaluation["paired_root_bootstrap_resamples"]),
            seed=int(evaluation["paired_root_bootstrap_seed"]),
        ),
        "performance_gate": None,
    }
    if output_path is not None:
        write_json(output_path, result)
    return result


def _bootstrap_root_mean(
    values: Mapping[str, float], *, resamples: int, seed: int
) -> dict[str, float]:
    if not values:
        raise ContractError("cannot bootstrap an empty root set")
    if any(not math.isfinite(value) for value in values.values()):
        raise ContractError("cannot bootstrap non-finite root values")
    roots = sorted(values)
    point = sum(values.values()) / len(values)
    rng = random.Random(seed)
    draws = sorted(
        sum(values[roots[rng.randrange(len(roots))]] for _ in roots) / len(roots)
        for _ in range(resamples)
    )
    return {
        "estimate": point,
        "ci95_low": draws[max(0, int(0.025 * resamples) - 1)],
        "ci95_high": draws[min(resamples - 1, int(0.975 * resamples))],
    }


def summarize_confirmation(
    report_paths: Sequence[str | Path],
    *,
    selection_path: str | Path,
    output_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Aggregate the frozen 3-seed × 5-condition confirmation panel by root."""

    config = load_config(config_path)
    selection = read_json(selection_path)
    selected = validate_frozen_selection(selection, config)
    seeds = tuple(config["training"]["final_training"]["training_seeds"])
    conditions = ("full_history", *config["evaluation"]["controls"])
    reports: dict[tuple[int, str], dict[str, Any]] = {}
    root_sets: set[frozenset[str]] = set()
    checkpoint_by_seed: dict[int, set[tuple[str, str, str]]] = {
        seed: set() for seed in seeds
    }
    input_identities: set[str] = set()
    for raw_path in report_paths:
        report = read_json(raw_path)
        seed = report.get("training_seed")
        condition = report.get("condition")
        if (
            report.get("protocol_id") != config["protocol_id"]
            or report.get("split") != "confirmation"
            or seed not in seeds
            or condition not in conditions
            or report.get("recipe") != selected.get("recipe")
            or report.get("training_epoch") != selected.get("epoch")
            or report.get("training_splits") != ["train", "dev"]
            or report.get("roots")
            != config["data"]["rule_sft_root_counts"]["confirmation"]
            or report.get("samples")
            != config["data"]["rule_sft_episode_counts"]["confirmation"]
        ):
            raise ContractError(f"confirmation report contract differs: {raw_path}")
        key = (int(seed), str(condition))
        if key in reports:
            raise ContractError("duplicate seed/condition confirmation report")
        root_values = report.get("root_values")
        expected_root_count = int(
            config["data"]["rule_sft_root_counts"]["confirmation"]
        )
        if not isinstance(root_values, Mapping) or len(root_values) != expected_root_count:
            raise ContractError("confirmation report lacks root values")
        for value in root_values.values():
            if (
                not isinstance(value, Mapping)
                or set(value) != {"edge_exact", "full_rule_exact"}
                or any(
                    not math.isfinite(float(value[key]))
                    or not 0.0 <= float(value[key]) <= 1.0
                    for key in ("edge_exact", "full_rule_exact")
                )
            ):
                raise ContractError("confirmation report has invalid root values")
        computed_edge = sum(
            float(value["edge_exact"]) for value in root_values.values()
        ) / len(root_values)
        computed_full = sum(
            float(value["full_rule_exact"]) for value in root_values.values()
        ) / len(root_values)
        if not math.isclose(
            computed_edge,
            float(report.get("root_macro_single_factor_edge_exact", math.nan)),
            rel_tol=0.0,
            abs_tol=1e-12,
        ) or not math.isclose(
            computed_full,
            float(report.get("root_macro_full_rule_exact", math.nan)),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ContractError("confirmation aggregate does not match root values")
        projector_identity = report.get("checkpoint_projector_sha256")
        artifact_identity = report.get("checkpoint_artifact_sha256")
        if (
            not isinstance(report.get("checkpoint_dir"), str)
            or not report["checkpoint_dir"]
            or not isinstance(projector_identity, str)
            or len(projector_identity) != 64
            or not isinstance(artifact_identity, str)
            or len(artifact_identity) != 64
        ):
            raise ContractError("confirmation checkpoint identity is malformed")
        root_sets.add(frozenset(str(root_id) for root_id in root_values))
        checkpoint_by_seed[int(seed)].add(
            (
                str(report.get("checkpoint_dir")),
                str(report.get("checkpoint_projector_sha256")),
                str(report.get("checkpoint_artifact_sha256")),
            )
        )
        input_identity = report.get("input_artifact_identity")
        if not isinstance(input_identity, str) or len(input_identity) != 64:
            raise ContractError("confirmation input artifact identity is malformed")
        if input_identity != selection.get("input_artifact_identity"):
            raise ContractError("confirmation data/latent differs from development")
        input_identities.add(input_identity)
        reports[key] = report
    expected_keys = {(seed, condition) for seed in seeds for condition in conditions}
    if set(reports) != expected_keys:
        raise ContractError("confirmation summary requires all 15 registered reports")
    if (
        len(root_sets) != 1
        or len(input_identities) != 1
        or any(len(values) != 1 for values in checkpoint_by_seed.values())
    ):
        raise ContractError("confirmation reports do not share roots/checkpoint within seed")
    roots = sorted(next(iter(root_sets)))
    if len(roots) != int(config["data"]["rule_sft_root_counts"]["confirmation"]):
        raise ContractError("confirmation root denominator differs")
    evaluation = config["evaluation"]
    resamples = int(evaluation["paired_root_bootstrap_resamples"])
    bootstrap_seed = int(evaluation["paired_root_bootstrap_seed"])

    def aggregate(condition: str, metric: str) -> dict[str, float]:
        values = {
            root_id: sum(
                float(reports[(seed, condition)]["root_values"][root_id][metric])
                for seed in seeds
            )
            / len(seeds)
            for root_id in roots
        }
        return _bootstrap_root_mean(
            values, resamples=resamples, seed=bootstrap_seed + len(metric) + len(condition)
        )

    def contrast(left: str, right: str, metric: str) -> dict[str, float]:
        values = {
            root_id: sum(
                float(reports[(seed, left)]["root_values"][root_id][metric])
                - float(reports[(seed, right)]["root_values"][root_id][metric])
                for seed in seeds
            )
            / len(seeds)
            for root_id in roots
        }
        return _bootstrap_root_mean(
            values,
            resamples=resamples,
            seed=bootstrap_seed + len(left) * 101 + len(right),
        )

    per_seed = {
        str(seed): {
            condition: {
                "root_macro_single_factor_edge_exact": reports[(seed, condition)][
                    "root_macro_single_factor_edge_exact"
                ],
                "root_macro_full_rule_exact": reports[(seed, condition)][
                    "root_macro_full_rule_exact"
                ],
            }
            for condition in conditions
        }
        for seed in seeds
    }
    result = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "split": "confirmation",
        "selected": dict(selected),
        "training_seeds": list(seeds),
        "root_count": len(roots),
        "aggregation": "average_registered_seeds_within_root_then_bootstrap_roots",
        "ci_scope": "root_sampling_conditional_on_three_registered_training_seeds",
        "headline": {
            "edge_exact": aggregate("full_history", "edge_exact"),
            "full_rule_exact": aggregate("full_history", "full_rule_exact"),
        },
        "registered_history_contrasts": {
            "full_history_minus_history_masked_edge_exact": contrast(
                "full_history", "history_masked", "edge_exact"
            ),
            "full_history_minus_cross_episode_swap_edge_exact": contrast(
                "full_history", "cross_episode_swap", "edge_exact"
            ),
        },
        "per_seed": per_seed,
        "performance_gate": None,
    }
    if output_path is not None:
        write_json(output_path, result)
    return result
