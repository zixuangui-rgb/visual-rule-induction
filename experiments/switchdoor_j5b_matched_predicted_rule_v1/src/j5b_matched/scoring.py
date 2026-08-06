from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from visual_rule_baseline.core import C0, RULE_BY_ID, RuleConfig, WorldSpec, parse_rule_json

from .common import (
    ContractError,
    canonical_json,
    package_root,
    read_json,
    read_jsonl,
    refuse_nonempty_directory,
    sha256_file,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import CONDITIONS, load_config
from .evidence import PREDICTED, OBSERVED, load_evidence
from .inference import audit_responses
from .panel import PANEL_MANIFEST, PRIVATE_INDEX, PUBLIC_REQUESTS, audit_panel
from .planning import TaskSpec, run_committed_plan, shortest_task_plan
from .solver import compatible_rules_for_record, solve_bundle


def _bootstrap_paired(
    differences: Sequence[float], *, resamples: int, seed: int
) -> dict[str, float]:
    if not differences:
        raise ContractError("paired root bootstrap needs at least one root")
    rng = random.Random(seed)
    n = len(differences)
    draws = sorted(
        mean(differences[rng.randrange(n)] for _ in range(n))
        for _ in range(resamples)
    )
    low = max(0, math.floor(0.025 * resamples))
    high = min(resamples - 1, math.ceil(0.975 * resamples) - 1)
    return {
        "estimate": mean(differences),
        "ci95_low": draws[low],
        "ci95_high": draws[high],
    }


def _extract_answer(raw_text: Any, profile: Mapping[str, Any]) -> str:
    if not isinstance(raw_text, str):
        raise ContractError("model raw_text must be text")
    raw = raw_text.strip()
    if profile.get("enable_thinking") is True and "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].strip()
    return raw


def _strict_result(
    response: Mapping[str, Any],
    *,
    gold: RuleConfig,
    profile: Mapping[str, Any],
) -> tuple[RuleConfig | None, str]:
    extracted = _extract_answer(response.get("raw_text"), profile)
    if response.get("answer_text") != extracted:
        raise ContractError("stored answer_text differs from frozen extraction")
    if response.get("truncated") is True:
        return None, "truncated_output"
    try:
        prediction = parse_rule_json(extracted)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None, "strict_json_invalid"
    if prediction == gold:
        return prediction, "strict_json_valid_semantic_exact"
    return prediction, "strict_json_valid_semantic_wrong"


def _validate_run_meta(
    *,
    root: Path,
    panel: Path,
    responses_path: Path,
    run_meta_path: Path,
    split: str,
) -> dict[str, Any]:
    config = load_config(root)
    meta = read_json(run_meta_path)
    expected = {
        "protocol_id": config["protocol_id"],
        "data_split": split,
        "formal_confirmation": split == "confirmation",
        "model_binding": config["model_run"]["model_binding"],
        "generation_profile": config["model_run"]["generation_profile"],
        "config_sha256": sha256_file(root / "config/experiment.json"),
        "panel_manifest_sha256": sha256_file(panel / PANEL_MANIFEST),
        "requests_sha256": sha256_file(panel / PUBLIC_REQUESTS),
        "responses_sha256": sha256_file(responses_path),
    }
    if not isinstance(meta, Mapping) or meta.get("schema_version") != 1:
        raise ContractError("run metadata schema differs")
    for key, value in expected.items():
        if canonical_json(meta.get(key)) != canonical_json(value):
            raise ContractError(f"run metadata differs: {key}")
    if (
        meta.get("mock") is not False
        or meta.get("request_seed_applied") is not True
        or meta.get("runtime_errors") != 0
        or meta.get("performance_gate") is not None
    ):
        raise ContractError("run metadata validity fields differ")
    return dict(meta)


def _execution_projection(
    prediction: RuleConfig | None,
    *,
    gold: RuleConfig,
    label: Mapping[str, Any],
    safety_cap: int,
) -> bool:
    if prediction is None:
        return False
    roles = {
        "mapping_critical": "mapping_critical",
        "response_critical": "response_critical",
    }
    successes: list[bool] = []
    for role, source_key in roles.items():
        spec = WorldSpec.from_mapping(label["world_specs"][source_key])
        task = TaskSpec.from_mapping(label["task_specs"][role])
        gold_plan = shortest_task_plan(spec, task, gold, max_actions=safety_cap)
        if gold_plan is None:
            raise ContractError("scorer found an unsolvable registered task")
        result = run_committed_plan(
            spec,
            task,
            true_rule=gold,
            supplied_rule=prediction,
            gold_shortest_actions=len(gold_plan),
            safety_cap=safety_cap,
        )
        successes.append(result.operational_success)
    return all(successes)


def _usage_input_tokens(response: Mapping[str, Any]) -> int | None:
    usage = response.get("usage")
    if not isinstance(usage, Mapping):
        return None
    for key in ("input_tokens", "prompt_tokens"):
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def score_experiment(
    output_dir: str | Path,
    *,
    data_dir: str | Path,
    evidence_dir: str | Path,
    panel_dir: str | Path,
    responses_path: str | Path,
    run_meta_path: str | Path,
    split: str = "confirmation",
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    data = Path(data_dir)
    panel = Path(panel_dir)
    responses_source = Path(responses_path)
    audit_panel(
        panel_dir=panel,
        data_dir=data,
        evidence_dir=evidence_dir,
        split=split,
        base=root,
    )
    audit_responses(panel, responses_source, require_complete=True)
    _validate_run_meta(
        root=root,
        panel=panel,
        responses_path=responses_source,
        run_meta_path=Path(run_meta_path),
        split=split,
    )
    labels = unique_by(
        read_jsonl(data / "scorer_only" / f"{split}_labels.jsonl"),
        "sample_id",
        label="private labels",
    )
    samples = unique_by(
        read_jsonl(data / "public" / f"{split}_samples.jsonl"),
        "sample_id",
        label="public samples",
    )
    if set(labels) != set(samples):
        raise ContractError("public/private scoring denominator differs")
    evidence = load_evidence(evidence_dir, expected_samples=samples, config=config)
    diagnostics = unique_by(
        read_jsonl(Path(evidence_dir) / "diagnostics.jsonl"),
        "sample_id",
        label="evidence diagnostics",
    )
    index = unique_by(
        read_jsonl(panel / PRIVATE_INDEX), "request_id", label="request index"
    )
    responses = unique_by(
        read_jsonl(responses_source), "request_id", label="responses"
    )
    if set(index) != set(responses):
        raise ContractError("request index and response set differ")
    profile = config["model_run"]["generation_profile"]
    safety_cap = int(config["tasks"]["safety_action_cap"])
    records: list[dict[str, Any]] = []
    prediction_by_key: dict[tuple[str, str], RuleConfig | None] = {}
    for request_id, private in index.items():
        sample_id = str(private["sample_id"])
        condition = str(private["condition"])
        if sample_id not in labels or condition not in CONDITIONS:
            raise ContractError("request index points outside the scoring contract")
        label = labels[sample_id]
        gold_id = str(label["gold_rule_id"])
        if gold_id not in RULE_BY_ID:
            raise ContractError("unknown gold rule ID")
        gold = RULE_BY_ID[gold_id]
        prediction, error_class = _strict_result(
            responses[request_id], gold=gold, profile=profile
        )
        prediction_by_key[(sample_id, condition)] = prediction
        full_exact = prediction == gold
        mapping_exact = prediction is not None and prediction.switch_mapping == gold.switch_mapping
        response_exact = prediction is not None and prediction.door_response == gold.door_response
        fixed = solve_bundle(evidence[(sample_id, condition)]["payload"])
        fixed_exact = fixed["rule_id"] == gold_id
        operational = _execution_projection(
            prediction,
            gold=gold,
            label=label,
            safety_cap=safety_cap,
        )
        if operational is not full_exact:
            raise ContractError(
                "fixed BFS projection is not equivalent to full-rule exact on a registered task"
            )
        records.append(
            {
                "schema_version": 1,
                "request_id": request_id,
                "sample_id": sample_id,
                "root_id": label["root_id"],
                "condition": condition,
                "gold_rule_id": gold_id,
                "prediction_rule_id": prediction.config_id.value if prediction else "invalid",
                "error_class": error_class,
                "strict_json_valid": prediction is not None,
                "truncated": error_class == "truncated_output",
                "full_rule_exact": full_exact,
                "mapping_exact": mapping_exact,
                "door_response_exact": response_exact,
                "fixed_decoder_rule_id": fixed["rule_id"],
                "fixed_decoder_exact": fixed_exact,
                "fixed_bfs_projection_success": operational,
                "input_character_count": private["input_character_count"],
                "input_token_count": _usage_input_tokens(responses[request_id]),
            }
        )
    if len(records) != len(labels) * 2:
        raise ContractError("scoring denominator is not two requests per sample")

    metrics: dict[str, Any] = {}
    roots_by_condition: dict[str, dict[str, list[dict[str, Any]]]] = {
        condition: defaultdict(list) for condition in CONDITIONS
    }
    for row in records:
        roots_by_condition[row["condition"]][row["root_id"]].append(row)
    root_values: dict[str, dict[str, float]] = {condition: {} for condition in CONDITIONS}
    for condition in CONDITIONS:
        for root_id, rows in roots_by_condition[condition].items():
            if len(rows) != 4 or {row["gold_rule_id"] for row in rows} != set(RULE_BY_ID):
                raise ContractError("root cluster does not contain balanced C0-C3")
            root_values[condition][root_id] = mean(
                float(row["full_rule_exact"]) for row in rows
            )
        condition_rows = [row for row in records if row["condition"] == condition]
        valid_rows = [row for row in condition_rows if row["strict_json_valid"]]
        class_counts = Counter(row["error_class"] for row in condition_rows)
        prediction_counts = Counter(row["prediction_rule_id"] for row in condition_rows)
        confusion = Counter(
            f"{row['gold_rule_id']}->{row['prediction_rule_id']}" for row in condition_rows
        )
        token_values = [row["input_token_count"] for row in condition_rows if row["input_token_count"] is not None]
        fixed_x_llm = Counter(
            f"fixed_{int(row['fixed_decoder_exact'])}_llm_{int(row['full_rule_exact'])}"
            for row in condition_rows
        )
        condition_records = [
            record
            for sample_id in labels
            for record in evidence[(sample_id, condition)]["payload"][
                "observer_records"
            ]
        ]
        warning_counts = Counter(
            warning
            for record in condition_records
            for warning in record["low_level_warnings"]
        )
        metrics[condition] = {
            "samples": len(condition_rows),
            "roots": len(root_values[condition]),
            "root_macro_full_rule_exact": mean(root_values[condition].values()),
            "sample_full_rule_exact": mean(float(row["full_rule_exact"]) for row in condition_rows),
            "mapping_exact": mean(float(row["mapping_exact"]) for row in condition_rows),
            "door_response_exact": mean(float(row["door_response_exact"]) for row in condition_rows),
            "strict_parse_rate": len(valid_rows) / len(condition_rows),
            "truncation_rate": class_counts["truncated_output"] / len(condition_rows),
            "exact_given_valid": (
                mean(float(row["full_rule_exact"]) for row in valid_rows)
                if valid_rows
                else None
            ),
            "fixed_decoder_exact": mean(float(row["fixed_decoder_exact"]) for row in condition_rows),
            "error_class_counts": dict(sorted(class_counts.items())),
            "prediction_distribution": dict(sorted(prediction_counts.items())),
            "confusion": dict(sorted(confusion.items())),
            "fixed_decoder_x_llm": dict(sorted(fixed_x_llm.items())),
            "low_level_warning_counts": dict(sorted(warning_counts.items())),
            "records_with_low_level_warning_rate": mean(
                float(bool(record["low_level_warnings"]))
                for record in condition_records
            ),
            "mean_input_character_count": mean(row["input_character_count"] for row in condition_rows),
            "mean_input_token_count_if_available": mean(token_values) if token_values else None,
        }
    root_ids = set(root_values[PREDICTED])
    if root_ids != set(root_values[OBSERVED]):
        raise ContractError("condition root sets differ")
    differences = [
        root_values[PREDICTED][root_id] - root_values[OBSERVED][root_id]
        for root_id in sorted(root_ids)
    ]
    contrast = _bootstrap_paired(
        differences,
        resamples=int(config["evaluation"]["paired_root_bootstrap_resamples"]),
        seed=int(config["evaluation"]["paired_root_bootstrap_seed"]),
    )
    discordance = Counter()
    for sample_id in labels:
        p = prediction_by_key[(sample_id, PREDICTED)] == RULE_BY_ID[labels[sample_id]["gold_rule_id"]]
        o = prediction_by_key[(sample_id, OBSERVED)] == RULE_BY_ID[labels[sample_id]["gold_rule_id"]]
        discordance[f"predicted_{int(p)}_observed_{int(o)}"] += 1

    full_3x3: dict[str, dict[str, int]] = defaultdict(lambda: {"exact": 0, "total": 0})
    action_sub_exact = 0
    for sample_id, label in labels.items():
        gold_id = str(label["gold_rule_id"])
        diagnostic = diagnostics[sample_id]
        action_sub_exact += int(
            solve_bundle(diagnostic["query_action_substitution_payload"])["rule_id"]
            == gold_id
        )
        for entry in diagnostic["full_3x3_records"]:
            key = f"predictor_{entry['predictor_seed']}__probe_{entry['probe_seed']}"
            compatible = compatible_rules_for_record(entry["record"])
            full_3x3[key]["exact"] += int(compatible == [gold_id])
            full_3x3[key]["total"] += 1
    sensitivity = {
        key: {
            **counts,
            "exact_rate": counts["exact"] / counts["total"],
        }
        for key, counts in sorted(full_3x3.items())
    }
    c0_rate = mean(
        float(label["gold_rule_id"] == C0.config_id.value) for label in labels.values()
    )
    if c0_rate != 0.25:
        raise ContractError("constant C0 control is not exactly 25%")

    report = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "split": split,
        "primary_metric": config["evaluation"]["primary_metric"],
        "primary_contrast": {
            "name": config["evaluation"]["primary_contrast"],
            **contrast,
            "unit": "paired_root",
            "interpretation": "negative values quantify insertion loss at this frozen operating point; a CI crossing zero is uncertainty, not equivalence",
        },
        "condition_metrics": metrics,
        "paired_sample_discordance": dict(sorted(discordance.items())),
        "controls": {
            "constant_c0_full_rule_exact": c0_rate,
            "fixed_bfs_projection_equal_to_full_rule_exact": True,
            "history_mask_checked_by_evidence_audit": True,
            "query_action_substitution_fixed_decoder_exact": action_sub_exact / len(labels),
            "full_3x3_fixed_decoder_sensitivity": sensitivity,
        },
        "scored_request_count": len(records),
        "formal_confirmation": split == "confirmation",
        "performance_gate": None,
        "claim_boundary": config["claim_boundary"],
    }
    destination = refuse_nonempty_directory(output_dir)
    write_jsonl(destination / "scored_records.jsonl", records)
    write_json(destination / "report.json", report)
    return report
