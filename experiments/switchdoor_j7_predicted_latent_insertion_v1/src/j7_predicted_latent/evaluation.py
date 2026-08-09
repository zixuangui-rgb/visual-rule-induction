from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    package_root,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .config import RULE_ORDER, load_config
from .data import audit_panel_against_j6
from .j6_adapter import load_j6_interface, make_rule_sample
from .latent import ObservedLatentStore, load_prediction_bundle
from .scoring import score_rule_predictions


def _score_condition(
    *,
    model: Any,
    panel: Sequence[Mapping[str, Any]],
    frame_provider: Any,
    condition: str,
    j6_identity: Mapping[str, Any],
    predictor_identity: Mapping[str, Any] | None,
    panel_sha256: str,
    panel_receipt_sha256: str,
    observed_identity: str,
    output_dir: Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    candidates = list(config["language_interface"]["canonical_candidates"])
    rows: list[dict[str, Any]] = []
    for row in panel:
        sample_id = str(row["sample_id"])
        frames = frame_provider(row)
        if not isinstance(frames, tuple) or len(frames) != 3:
            raise ContractError(
                "LLM-visible trajectory must contain exactly three latents"
            )
        sample = make_rule_sample(sample_id, frames)
        scores = [float(value) for value in model.score_candidates(sample, candidates)]
        if len(scores) != 4 or any(not math.isfinite(value) for value in scores):
            raise ContractError(
                "candidate scorer returned missing or non-finite values"
            )
        best = max(range(4), key=lambda index: (scores[index], -index))
        rows.append(
            {
                "schema_version": 1,
                "sample_id": sample_id,
                "root_id": str(row["root_id"]),
                "gold_rule_id": str(row["gold_rule_id"]),
                "condition": condition,
                "j6_seed": int(j6_identity["seed"]),
                "predictor_seed": (
                    None
                    if predictor_identity is None
                    else int(predictor_identity["seed"])
                ),
                "predicted_rule_id": RULE_ORDER[best],
                "candidate_mean_log_likelihood": {
                    RULE_ORDER[index]: scores[index] for index in range(4)
                },
            }
        )
    scored = score_rule_predictions(rows)
    expected_roots = int(config["data"]["roots"])
    expected_samples = int(config["data"]["samples"])
    if scored["roots"] != expected_roots or scored["samples"] != expected_samples:
        raise ContractError("evaluation denominator differs from the registered panel")
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    report_path = output_dir / "report.json"
    if predictions_path.exists() or report_path.exists():
        raise ContractError("refusing to overwrite an existing J7 evaluation cell")
    write_jsonl(predictions_path, rows)
    report = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "condition": condition,
        "j6_seed": int(j6_identity["seed"]),
        "predictor_seed": (
            None if predictor_identity is None else int(predictor_identity["seed"])
        ),
        "j6_checkpoint": dict(j6_identity),
        "predictor": None if predictor_identity is None else dict(predictor_identity),
        "panel_sha256": panel_sha256,
        "panel_receipt_sha256": panel_receipt_sha256,
        "observed_input_artifact_identity": observed_identity,
        "prompt_sha256": sha256_file(package_root() / "prompts" / "rule_inference.txt"),
        "llm_visible_contract": "three_latent_frames_plus_fixed_INTERACT_text_and_frozen_prompt_only",
        "predictions_file": predictions_path.name,
        "predictions_sha256": sha256_file(predictions_path),
        **scored,
        "performance_gate": None,
    }
    write_json(report_path, report)
    return report


def evaluate_projector_checkpoint(
    *,
    panel_path: str | Path,
    panel_receipt_path: str | Path,
    j6_data_dir: str | Path,
    observed_latent_dir: str | Path,
    j6_runtime_path: str | Path,
    j6_checkpoint_dir: str | Path,
    j6_seed: int,
    prediction_receipt_paths: Sequence[str | Path],
    output_dir: str | Path,
    expected_j6_artifact_sha256: str,
    config_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate one J6 checkpoint on two observed and all predicted conditions."""

    config = load_config(config_path)
    audit_panel_against_j6(
        panel_path,
        panel_receipt_path,
        j6_data_dir,
        config_path=config_path,
    )
    panel_source = Path(panel_path)
    receipt_source = Path(panel_receipt_path)
    panel_receipt = read_json(receipt_source)
    panel_sha = sha256_file(panel_source)
    if panel_receipt.get("panel_sha256") != panel_sha:
        raise ContractError("panel differs from its receipt")
    panel = read_jsonl(panel_source)
    observed = ObservedLatentStore(j6_data_dir, observed_latent_dir)
    model, j6_identity = load_j6_interface(
        runtime_path=j6_runtime_path,
        checkpoint_dir=j6_checkpoint_dir,
        expected_seed=j6_seed,
        expected_artifact_sha256=expected_j6_artifact_sha256,
        expected_input_artifact_identity=observed.identity,
        config_path=config_path,
    )
    destination = Path(output_dir) / f"j6_{j6_seed}"
    reports: list[dict[str, Any]] = []
    reports.append(
        _score_condition(
            model=model,
            panel=panel,
            frame_provider=lambda row: tuple(
                observed.load(frame_id) for frame_id in row["support_frame_ids"]
            ),
            condition="observed_support",
            j6_identity=j6_identity,
            predictor_identity=None,
            panel_sha256=panel_sha,
            panel_receipt_sha256=sha256_file(receipt_source),
            observed_identity=observed.identity,
            output_dir=destination / "observed_support",
            config=config,
        )
    )
    reports.append(
        _score_condition(
            model=model,
            panel=panel,
            frame_provider=lambda row: tuple(
                observed.load(frame_id) for frame_id in row["query_frame_ids"]
            ),
            condition="observed_query",
            j6_identity=j6_identity,
            predictor_identity=None,
            panel_sha256=panel_sha,
            panel_receipt_sha256=sha256_file(receipt_source),
            observed_identity=observed.identity,
            output_dir=destination / "observed_query",
            config=config,
        )
    )

    registered_predictors = {
        int(row["seed"]): str(row["checkpoint_sha256"])
        for row in config["upstream"]["j2f_predictors"]
    }
    seen_predictors: set[int] = set()
    panel_index = {str(row["sample_id"]): row for row in panel}
    for raw_receipt_path in prediction_receipt_paths:
        prediction_receipt_path = Path(raw_receipt_path)
        prediction_receipt = read_json(prediction_receipt_path)
        predictor = prediction_receipt.get("predictor")
        if not isinstance(predictor, Mapping):
            raise ContractError("prediction receipt lacks predictor identity")
        predictor_seed = int(predictor.get("seed", -1))
        if (
            prediction_receipt.get("protocol_id") != config["protocol_id"]
            or prediction_receipt.get("panel_sha256") != panel_sha
            or prediction_receipt.get("panel_receipt_sha256")
            != sha256_file(receipt_source)
            or prediction_receipt.get("samples") != int(config["data"]["samples"])
            or prediction_receipt.get("observed_input_artifact_identity")
            != observed.identity
            or prediction_receipt.get("bundle_dtype") != "float32"
            or prediction_receipt.get("prediction_compute_dtype") != "float32"
            or prediction_receipt.get("open_loop_step2_input") != "q1_open"
            or prediction_receipt.get("teacher_forced_step2_input") != "q1_observed"
            or prediction_receipt.get("performance_gate") is not None
            or predictor_seed not in registered_predictors
            or predictor.get("checkpoint_sha256")
            != registered_predictors[predictor_seed]
            or predictor_seed in seen_predictors
        ):
            raise ContractError(
                "prediction receipt predictor is unregistered or duplicated"
            )
        bundle_path = prediction_receipt_path.parent / str(
            prediction_receipt.get("bundle_path")
        )
        bundle, verified_receipt = load_prediction_bundle(
            bundle_path, prediction_receipt_path
        )
        offsets = {
            sample_id: index for index, sample_id in enumerate(bundle["sample_ids"])
        }
        if set(offsets) != set(panel_index):
            raise ContractError("prediction bundle and panel sample sets differ")
        seen_predictors.add(predictor_seed)

        def teacher_frames(
            row: Mapping[str, Any],
            _offsets: Mapping[str, int] = offsets,
            _bundle: Mapping[str, Any] = bundle,
        ) -> tuple[Any, Any, Any]:
            offset = _offsets[str(row["sample_id"])]
            return (
                observed.load(row["query_frame_ids"][0]),
                observed.load(row["query_frame_ids"][1]),
                _bundle["q2_teacher"][offset],
            )

        def open_frames(
            row: Mapping[str, Any],
            _offsets: Mapping[str, int] = offsets,
            _bundle: Mapping[str, Any] = bundle,
        ) -> tuple[Any, Any, Any]:
            offset = _offsets[str(row["sample_id"])]
            return (
                observed.load(row["query_frame_ids"][0]),
                _bundle["q1_open"][offset],
                _bundle["q2_open"][offset],
            )

        reports.append(
            _score_condition(
                model=model,
                panel=panel,
                frame_provider=teacher_frames,
                condition="teacher_forced_query",
                j6_identity=j6_identity,
                predictor_identity={
                    **verified_receipt["predictor"],
                    "bundle_sha256": verified_receipt["bundle_sha256"],
                    "prediction_receipt_sha256": sha256_file(prediction_receipt_path),
                },
                panel_sha256=panel_sha,
                panel_receipt_sha256=sha256_file(receipt_source),
                observed_identity=observed.identity,
                output_dir=destination
                / "teacher_forced_query"
                / f"predictor_{predictor_seed}",
                config=config,
            )
        )
        reports.append(
            _score_condition(
                model=model,
                panel=panel,
                frame_provider=open_frames,
                condition="open_loop_predicted_query",
                j6_identity=j6_identity,
                predictor_identity={
                    **verified_receipt["predictor"],
                    "bundle_sha256": verified_receipt["bundle_sha256"],
                    "prediction_receipt_sha256": sha256_file(prediction_receipt_path),
                },
                panel_sha256=panel_sha,
                panel_receipt_sha256=sha256_file(receipt_source),
                observed_identity=observed.identity,
                output_dir=destination
                / "open_loop_predicted_query"
                / f"predictor_{predictor_seed}",
                config=config,
            )
        )
    if seen_predictors != set(registered_predictors):
        raise ContractError(
            "one or more registered predictor bundles were not evaluated"
        )
    write_json(
        destination / "evaluation_index.json",
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "j6_seed": j6_seed,
            "reports": [
                {
                    "condition": report["condition"],
                    "predictor_seed": report["predictor_seed"],
                    "relative_path": str(
                        (
                            destination
                            / report["condition"]
                            / (
                                "report.json"
                                if report["predictor_seed"] is None
                                else f"predictor_{report['predictor_seed']}/report.json"
                            )
                        ).relative_to(destination)
                    ),
                }
                for report in reports
            ],
            "performance_gate": None,
        },
    )
    return reports
