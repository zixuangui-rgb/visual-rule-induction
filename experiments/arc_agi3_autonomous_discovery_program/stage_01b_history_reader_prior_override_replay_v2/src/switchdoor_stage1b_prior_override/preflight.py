"""Model-free aggregate assay qualification on a fixed fresh root bank."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .bindings import prime_stage1a_binding, stage1b_v1_modules
from .config import (
    PANEL,
    PRIORS,
    PROTOCOL_ID,
    TARGETS,
    ContractError,
    condition_role,
    file_sha256,
    probability_pair,
    scientific_config_sha256,
    scientific_implementation_sha256,
    split_root_count,
    utc_now,
    value_sha256,
    write_json,
)
from .data import (
    STAGE1A_SOURCE_PANEL,
    data_paths,
    histories_path,
    load_roots,
    roots_path,
    verify_root_bank,
)
from .lineage import (
    verify_confirmation_exposure,
    verify_model_free_assay_certificate,
)
from .stats import factor_cell_key, gate_at_least, stratified_root_bootstrap

PREFLIGHT_SCHEMA = "stage01b-prior-override-model-free-preflight-v2"
CONFIRMATION_ASSAY_SCHEMA = "stage01b-prior-override-confirmation-assay-v2"
BRANCH_SCHEMA = "stage01b-prior-override-preflight-branch-v2"
ASSAY_AUDIT_SCHEMA = "stage01b-prior-override-model-free-assay-audit-v2"


def _frame_inventory(base: str | Path | None) -> list[str]:
    directory = data_paths(base)["frames"]
    if not directory.is_dir():
        return []
    return sorted({file_sha256(path) for path in directory.rglob("*") if path.is_file()})


def _compatible_replay_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Expose only the seed key consumed by the frozen v1 L2 executor."""

    return {
        "design": {
            "randomization": {
                "history_shuffle_seed": int(config["design"]["randomization"]["arm_order_seed"])
            }
        }
    }


def _minimal_history(
    root: Mapping[str, Any],
    *,
    p_green: float,
    target: str,
    stage1a: Mapping[str, Any],
) -> dict[str, Any]:
    env = stage1a["env"]
    layout_value = root["levels"][1]["layout"]
    initial = env.state_to_dict(env.initial_state(env.layout_from_dict(layout_value)))
    exact = [1.0, 0.0] if target == "green" else [0.0, 1.0]
    return {
        "root_id": root["root_id"],
        "panel": PANEL,
        "target": target,
        "l2_snapshot": {
            "layout": layout_value,
            "layout_id": root["levels"][1]["layout_id"],
            "public_state": initial,
            "exact_belief": exact,
            "prior": [float(p_green), 1.0 - float(p_green)],
            "action_cap": int(root["shared_per_level_action_cap"]),
        },
    }


def _first_feedback(level: Mapping[str, Any]) -> tuple[str, str]:
    trace = level.get("trace")
    if not isinstance(trace, Sequence) or isinstance(trace, (str, bytes)):
        raise ContractError("preflight L1 trace is missing")
    for event in trace:
        if isinstance(event, Mapping) and event.get("reached_goal") is not None:
            return str(event["reached_goal"]), str(event["status"])
    raise ContractError("preflight L1 has no factual goal-entry event")


def _branch_signature(branch: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "success": bool(branch["l2_success"]),
        "capped_cost": int(branch["l2_capped_cost"]),
        "first_intent": branch["first_intent"],
        "actions": [step.get("action") for step in branch["trace"]],
        "statuses": [step.get("status") for step in branch["trace"]],
        "states_after": [step.get("state_after") for step in branch["trace"]],
    }


def _reference_signature(level: Mapping[str, Any]) -> dict[str, Any]:
    trace = level.get("trace")
    if not isinstance(trace, Sequence) or isinstance(trace, (str, bytes)):
        raise ContractError("Stage 1A L2 reference trace is missing")
    return {
        "success": bool(level["success"]),
        "capped_cost": int(level["capped_cost"]),
        "first_intent": level["first_intent"],
        "actions": [step.get("action") for step in trace if isinstance(step, Mapping)],
        "statuses": [step.get("status") for step in trace if isinstance(step, Mapping)],
        "states_after": [step.get("state_after") for step in trace if isinstance(step, Mapping)],
    }


def evaluate_model_free_roots(
    config: Mapping[str, Any],
    roots: Sequence[Mapping[str, Any]],
    *,
    stage1a_base: str | Path,
    v1_base: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate every emitted root; there is deliberately no eligibility filter."""

    stage1a = prime_stage1a_binding(v1_base=v1_base, stage1a_base=stage1a_base)
    modules = stage1b_v1_modules(v1_base)
    stage1a_config = modules.bindings.load_stage1a_config(stage1a_base)
    replay_config = _compatible_replay_config(config)
    rows: list[dict[str, Any]] = []
    for root in roots:
        source_root = dict(root)
        source_root["panel"] = STAGE1A_SOURCE_PANEL
        for p_green in PRIORS:
            for target in TARGETS:
                source = stage1a["runner"].run_dyad_row(
                    stage1a_config,
                    source_root,
                    arm="active_goal_main",
                    target=target,
                    p_green=float(p_green),
                )
                levels = source.get("levels")
                if not isinstance(levels, Sequence) or len(levels) != 2:
                    raise ContractError("preflight Stage 1A source lacks L1/L2")
                l1, l2 = levels
                history = _minimal_history(root, p_green=p_green, target=target, stage1a=stage1a)
                exact = probability_pair(history["l2_snapshot"]["exact_belief"])
                reset = probability_pair(history["l2_snapshot"]["prior"])
                flipped = exact[1], exact[0]
                exact_branch = modules.replay.run_l2_branch(replay_config, history, exact)
                reset_branch = modules.replay.run_l2_branch(replay_config, history, reset)
                flipped_branch = modules.replay.run_l2_branch(replay_config, history, flipped)
                first_goal, first_status = _first_feedback(l1)
                exact_match = _branch_signature(exact_branch) == _reference_signature(l2)
                rows.append(
                    {
                        "protocol_id": PROTOCOL_ID,
                        "schema_version": BRANCH_SCHEMA,
                        "root_id": root["root_id"],
                        "factor_cell": root["factor_cell"],
                        "p_green": float(p_green),
                        "target": target,
                        "condition_role": condition_role(p_green, target),
                        "first_factual_goal": first_goal,
                        "first_factual_goal_status": first_status,
                        "exact": {
                            "efficiency": exact_branch["l2_efficiency"],
                            "first_intent": exact_branch["first_intent"],
                            "success": exact_branch["l2_success"],
                        },
                        "reset": {
                            "efficiency": reset_branch["l2_efficiency"],
                            "first_intent": reset_branch["first_intent"],
                            "success": reset_branch["l2_success"],
                        },
                        "flipped": {
                            "efficiency": flipped_branch["l2_efficiency"],
                            "first_intent": flipped_branch["first_intent"],
                            "success": flipped_branch["l2_success"],
                        },
                        "exact_replay_match": exact_match,
                    }
                )
    return rows


def _atomic_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ContractError(f"refusing to overwrite preflight branches: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(
                    json.dumps(
                        dict(row),
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise ContractError(f"refusing to overwrite model-free assay rows: {path}") from error
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_branch_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ContractError(f"non-object assay row at {path}:{line_number}")
                rows.append(value)
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot read model-free assay rows: {path}") from error
    return rows


def _verify_branch_evidence(
    config: Mapping[str, Any],
    certificate: Mapping[str, Any],
    *,
    split: str,
    base: str | Path | None,
    stage1a_base: str | Path,
    v1_base: str | Path | None,
    certificate_path: str | Path,
    expected_root_audit_sha256: str,
) -> None:
    branch_path = data_paths(base)["data"] / (
        "preflight_branches.jsonl" if split == "preflight" else "confirmation_assay_branches.jsonl"
    )
    if not branch_path.is_file() or file_sha256(branch_path) != certificate.get(
        "branch_rows_sha256"
    ):
        raise ContractError("model-free assay certificate does not bind its raw branch rows")
    rows = _read_branch_rows(branch_path)
    roots = load_roots(split, base=base)
    expected_root_ids = {str(root["root_id"]) for root in roots}
    observed_keys: set[tuple[str, float, str]] = set()
    for row in rows:
        try:
            key = str(row["root_id"]), float(row["p_green"]), str(row["target"])
        except (KeyError, TypeError, ValueError) as error:
            raise ContractError("model-free assay row identity is malformed") from error
        if (
            row.get("protocol_id") != PROTOCOL_ID
            or row.get("schema_version") != BRANCH_SCHEMA
            or key[0] not in expected_root_ids
            or key[1] not in PRIORS
            or key[2] not in TARGETS
            or row.get("condition_role") != condition_role(key[1], key[2])
            or key in observed_keys
        ):
            raise ContractError("model-free assay raw row registry differs")
        observed_keys.add(key)
    expected_keys = {
        (root_id, float(prior), target)
        for root_id in expected_root_ids
        for prior in PRIORS
        for target in TARGETS
    }
    if observed_keys != expected_keys or len(rows) != certificate.get("branch_rows"):
        raise ContractError("model-free assay raw rows do not close the fixed denominator")
    summaries, gates = _score_assay(
        config,
        rows,
        decision_name="preflight_assay" if split == "preflight" else "confirmation_assay",
    )
    if summaries != certificate.get("metrics") or gates != certificate.get("gates"):
        raise ContractError("model-free assay certificate does not recompute from raw rows")

    # The aggregate can be internally self-consistent while its raw branches
    # are fictitious.  Re-run the frozen symbolic source once and bind the
    # exact row payload to an immutable audit.  Later commands may reuse that
    # audit only while every source/artifact digest remains unchanged.
    def row_key(row: Mapping[str, Any]) -> tuple[str, float, str]:
        return str(row["root_id"]), float(row["p_green"]), str(row["target"])

    sorted_rows = sorted(rows, key=row_key)
    stage1a_identity = dict(stage1b_v1_modules(v1_base).bindings.stage1a_identity(stage1a_base))
    certificate_self_hash_field = (
        "preflight_certificate_sha256"
        if split == "preflight"
        else "confirmation_assay_certificate_sha256"
    )
    audit_path = data_paths(base)["audits"] / f"{split}_assay_audit.json"
    stable_audit = {
        "audit_schema": ASSAY_AUDIT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "stage1a_identity": stage1a_identity,
        "split": split,
        "formal": True,
        "root_bank_sha256": certificate["root_bank_sha256"],
        "root_audit_sha256": expected_root_audit_sha256,
        "branch_rows_sha256": certificate["branch_rows_sha256"],
        "branch_rows_value_sha256": value_sha256(sorted_rows),
        "branch_rows": len(rows),
        "certificate_sha256": certificate[certificate_self_hash_field],
        "certificate_file_sha256": file_sha256(certificate_path),
        "source_rows_recomputed_exactly": True,
        "status": "PASS",
    }
    if certificate.get("root_audit_sha256") != expected_root_audit_sha256:
        raise ContractError("model-free assay certificate binds another root audit")
    if audit_path.is_file():
        try:
            existing = json.loads(audit_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ContractError("cannot read existing model-free assay audit") from error
        if not isinstance(existing, Mapping):
            raise ContractError("existing model-free assay audit is not an object")
        payload = {key: value for key, value in existing.items() if key != "audit_sha256"}
        stable_fields = set(stable_audit)
        if existing.get("audit_sha256") != value_sha256(payload) or any(
            existing.get(key) != stable_audit[key] for key in stable_fields
        ):
            raise ContractError("existing model-free assay audit differs from current sources")
        return

    recomputed = evaluate_model_free_roots(
        config,
        roots,
        stage1a_base=stage1a_base,
        v1_base=v1_base,
    )
    if sorted(recomputed, key=row_key) != sorted_rows:
        raise ContractError("model-free assay raw rows differ from frozen Stage 1A replay")
    audit = {**stable_audit, "audited_at_utc": utc_now()}
    audit["audit_sha256"] = value_sha256(audit)
    write_json(audit_path, audit)


def _root_metric_rows(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
) -> list[tuple[tuple[str, str, str], float]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["root_id"]), []).append(row)
    result: list[tuple[tuple[str, str, str], float]] = []
    for root_id, root_rows in grouped.items():
        if len(root_rows) != 4:
            raise ContractError(f"preflight root {root_id} lacks the complete four-cell grid")
        conflict = [row for row in root_rows if row["condition_role"] == "prior_conflict"]
        consistent = [row for row in root_rows if row["condition_role"] == "prior_consistent"]
        if len(conflict) != 2 or len(consistent) != 2:
            raise ContractError("preflight conflict/consistent grid changed")
        if metric == "exact_minus_reset_conflict_efficiency":
            selected = [
                float(row["exact"]["efficiency"]) - float(row["reset"]["efficiency"])
                for row in conflict
            ]
        elif metric == "exact_reset_conflict_disagreement":
            selected = [
                float(row["exact"]["first_intent"] != row["reset"]["first_intent"])
                for row in conflict
            ]
        elif metric == "exact_flipped_conflict_disagreement":
            selected = [
                float(row["exact"]["first_intent"] != row["flipped"]["first_intent"])
                for row in conflict
            ]
        elif metric == "exact_reset_consistent_agreement":
            selected = [
                float(row["exact"]["first_intent"] == row["reset"]["first_intent"])
                for row in consistent
            ]
        elif metric == "conflict_first_feedback_continue":
            selected = [float(row["first_factual_goal_status"] == "CONTINUE") for row in conflict]
        elif metric == "consistent_first_feedback_win":
            selected = [float(row["first_factual_goal_status"] == "WIN") for row in consistent]
        elif metric == "exact_replay_match":
            selected = [float(row["exact_replay_match"]) for row in root_rows]
        else:
            raise ContractError(f"unknown preflight metric: {metric}")
        result.append((factor_cell_key(root_rows[0]["factor_cell"]), sum(selected) / len(selected)))
    return result


def _score_assay(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    decision_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bootstrap = config["statistics"]["bootstrap"]
    metric_names = (
        "exact_minus_reset_conflict_efficiency",
        "exact_reset_conflict_disagreement",
        "exact_flipped_conflict_disagreement",
        "exact_reset_consistent_agreement",
        "conflict_first_feedback_continue",
        "consistent_first_feedback_win",
        "exact_replay_match",
    )
    summaries = {
        name: stratified_root_bootstrap(
            _root_metric_rows(rows, name),
            replicates=int(bootstrap["replicates"]),
            seed=int(bootstrap["seed"]) + index,
            confidence_level=float(bootstrap["confidence_level"]),
        )
        for index, name in enumerate(metric_names)
    }
    decision = config["decision"][decision_name]
    specifications = {
        "exact_minus_reset_conflict_efficiency": (
            float(decision["exact_minus_reset_conflict_efficiency_point_min"]),
            float(decision["exact_minus_reset_conflict_efficiency_ci_lower_strictly_above"]),
            True,
        ),
        "exact_reset_conflict_disagreement": (
            float(decision["exact_reset_conflict_first_intent_disagreement_point_min"]),
            float(decision["exact_reset_conflict_first_intent_disagreement_ci_lower_min"]),
            False,
        ),
        "exact_flipped_conflict_disagreement": (
            float(decision["exact_flipped_first_intent_disagreement_point_min"]),
            float(decision["exact_flipped_first_intent_disagreement_ci_lower_min"]),
            False,
        ),
        "exact_reset_consistent_agreement": (
            float(decision["consistent_exact_reset_first_intent_agreement_point_min"]),
            float(decision["consistent_exact_reset_first_intent_agreement_ci_lower_min"]),
            False,
        ),
        "exact_replay_match": (1.0, 1.0, False),
    }
    if decision_name == "preflight_assay":
        specifications.update(
            {
                "conflict_first_feedback_continue": (
                    float(decision["conflict_first_factual_goal_entry_continue_point_min"]),
                    float(decision["conflict_first_factual_goal_entry_continue_ci_lower_min"]),
                    False,
                ),
                "consistent_first_feedback_win": (
                    float(decision["consistent_first_factual_goal_entry_win_point_min"]),
                    float(decision["consistent_first_factual_goal_entry_win_ci_lower_min"]),
                    False,
                ),
            }
        )
    gates = []
    for name, (point, lower, strict) in specifications.items():
        summary = summaries[name]
        passed = gate_at_least(summary, point_min=point, ci_lower_min=lower, strict_ci=strict)
        gates.append(
            {
                "gate_id": name,
                "view": (
                    "all_registered_cells"
                    if name == "exact_replay_match"
                    else "consistent_equal"
                    if "consistent" in name
                    else "conflict_equal"
                ),
                **summary,
                "threshold": {
                    "point_min": point,
                    "ci_lower": lower,
                    "ci_strict": strict,
                },
                "status": "PASS" if passed else "FAIL",
            }
        )
    return summaries, gates


def score_preflight(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return _score_assay(config, rows, decision_name="preflight_assay")


def run_preflight(
    config: Mapping[str, Any],
    *,
    stage1a_base: str | Path,
    v1_data_base: str | Path | None,
    v1_base: str | Path | None = None,
    base: str | Path | None = None,
    formal: bool = True,
) -> dict[str, Any]:
    branches_path = data_paths(base)["data"] / "preflight_branches.jsonl"
    destination = data_paths(base)["receipts"] / "preflight_certificate.json"
    if branches_path.exists() or destination.exists():
        raise ContractError("refusing to recompute or overwrite frozen preflight artifacts")
    root_audit = verify_root_bank(
        config,
        "preflight",
        stage1a_base=stage1a_base,
        v1_data_base=v1_data_base,
        v1_base=v1_base,
        base=base,
        formal=formal,
    )
    roots = load_roots("preflight", base=base)
    expected = split_root_count(config, "preflight") if formal else len(roots)
    if len(roots) != expected:
        raise ContractError("preflight root denominator changed")
    rows = evaluate_model_free_roots(config, roots, stage1a_base=stage1a_base, v1_base=v1_base)
    summaries, gates = score_preflight(config, rows)
    _atomic_jsonl(branches_path, rows)
    parity_ok = next(
        gate["status"] == "PASS" for gate in gates if gate["gate_id"] == "exact_replay_match"
    )
    assay_ok = all(
        gate["status"] == "PASS" for gate in gates if gate["gate_id"] != "exact_replay_match"
    )
    passed = parity_ok and assay_ok
    certificate = {
        "receipt_schema": PREFLIGHT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "stage1a_identity": root_audit["stage1a_identity"],
        "root_audit_sha256": root_audit["audit_sha256"],
        "status": "PASS" if passed else "FAIL",
        "terminal_state": (
            None
            if passed
            else "CONTRACT_INVALID"
            if not parity_ok
            else "PREFLIGHT_ASSAY_NOT_FALSIFIABLE"
        ),
        "split": "preflight",
        "formal": bool(formal),
        "independent_roots": len(roots),
        "branch_rows": len(rows),
        "root_bank_sha256": file_sha256(roots_path("preflight", base=base)),
        "branch_rows_sha256": file_sha256(branches_path),
        "metrics": summaries,
        "gates": gates,
        "model_artifacts_read": [],
        "learned_model_calls": 0,
        "selection_uses_model_outputs": False,
        "per_root_assay_filtering": False,
        "redraw_or_replenishment": False,
        "generated_at_utc": utc_now(),
    }
    certificate["preflight_certificate_sha256"] = value_sha256(certificate)
    write_json(destination, certificate)
    return {**certificate, "certificate_path": str(destination)}


def run_confirmation_assay(
    config: Mapping[str, Any],
    *,
    stage1a_base: str | Path,
    v1_data_base: str | Path | None,
    confirmation_exposure: str | Path,
    v1_base: str | Path | None = None,
    base: str | Path | None = None,
    prior_v2_base: str | Path | None = None,
) -> dict[str, Any]:
    """Re-check assay headroom on all fresh confirmation roots before RGB/model use."""

    branches_path = data_paths(base)["data"] / "confirmation_assay_branches.jsonl"
    destination = data_paths(base)["receipts"] / "confirmation_assay_certificate.json"
    if branches_path.exists() or destination.exists():
        raise ContractError("refusing to recompute or overwrite confirmation assay artifacts")
    if (
        histories_path("confirmation", base=base).exists()
        or (data_paths(base)["receipts"] / "confirmation_histories.json").exists()
    ):
        raise ContractError("confirmation assay must precede history/RGB materialization")
    pre_history_frame_ids = _frame_inventory(base)
    exposure = verify_confirmation_exposure(
        config,
        confirmation_exposure,
        require_open=True,
    )
    root_audit = verify_root_bank(
        config,
        "confirmation",
        stage1a_base=stage1a_base,
        v1_data_base=v1_data_base,
        v1_base=v1_base,
        base=base,
        formal=True,
        confirmation_exposure=confirmation_exposure,
        prior_v2_base=prior_v2_base,
    )
    roots = load_roots("confirmation", base=base)
    expected = split_root_count(config, "confirmation")
    if len(roots) != expected:
        raise ContractError("confirmation assay root denominator changed")
    rows = evaluate_model_free_roots(
        config,
        roots,
        stage1a_base=stage1a_base,
        v1_base=v1_base,
    )
    summaries, gates = _score_assay(
        config,
        rows,
        decision_name="confirmation_assay",
    )
    _atomic_jsonl(branches_path, rows)
    parity_ok = next(
        gate["status"] == "PASS" for gate in gates if gate["gate_id"] == "exact_replay_match"
    )
    assay_ok = all(
        gate["status"] == "PASS" for gate in gates if gate["gate_id"] != "exact_replay_match"
    )
    passed = parity_ok and assay_ok
    certificate = {
        "receipt_schema": CONFIRMATION_ASSAY_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "stage1a_identity": root_audit["stage1a_identity"],
        "root_audit_sha256": root_audit["audit_sha256"],
        "status": "PASS" if passed else "FAIL",
        "terminal_state": (
            None
            if passed
            else "CONTRACT_INVALID"
            if not parity_ok
            else "ASSAY_INDETERMINATE_NO_BELIEF_HEADROOM"
        ),
        "split": "confirmation",
        "formal": True,
        "independent_roots": len(roots),
        "branch_rows": len(rows),
        "root_bank_sha256": file_sha256(roots_path("confirmation", base=base)),
        "branch_rows_sha256": file_sha256(branches_path),
        "confirmation_exposure_sha256": exposure["exposure_receipt_sha256"],
        "metrics": summaries,
        "gates": gates,
        "model_artifacts_read": [],
        "learned_model_calls": 0,
        "selection_uses_model_outputs": False,
        "per_root_assay_filtering": False,
        "redraw_or_replenishment": False,
        "pre_history_frame_ids": pre_history_frame_ids,
        "pre_history_frame_count": len(pre_history_frame_ids),
        "pre_history_frame_set_sha256": value_sha256(pre_history_frame_ids),
        "generated_at_utc": utc_now(),
    }
    certificate["confirmation_assay_certificate_sha256"] = value_sha256(certificate)
    write_json(destination, certificate)
    return {**certificate, "certificate_path": str(destination)}


def verify_assay_certificate(
    config: Mapping[str, Any],
    path: str | Path,
    *,
    split: str,
    base: str | Path | None = None,
    require_pass: bool = True,
    stage1a_base: str | Path,
    v1_base: str | Path | None = None,
    expected_root_audit_sha256: str,
) -> dict[str, Any]:
    """Verify the immutable scientific identity and root-bank binding of an assay."""
    exposure_sha = None
    if split == "confirmation":
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ContractError("cannot read confirmation assay certificate") from error
        if not isinstance(raw, Mapping):
            raise ContractError("confirmation assay certificate is not an object")
        exposure_sha = raw.get("confirmation_exposure_sha256")
    try:
        certificate = verify_model_free_assay_certificate(
            config,
            path,
            split=split,
            expected_root_bank_sha256=file_sha256(roots_path(split, base=base)),
            expected_confirmation_exposure_sha256=(
                None if exposure_sha is None else str(exposure_sha)
            ),
            require_pass=require_pass,
        )
        _verify_branch_evidence(
            config,
            certificate,
            split=split,
            base=base,
            stage1a_base=stage1a_base,
            v1_base=v1_base,
            certificate_path=path,
            expected_root_audit_sha256=expected_root_audit_sha256,
        )
        return certificate
    except Exception as error:
        raise ContractError(f"{split} assay certificate verification failed") from error


__all__ = [
    "ASSAY_AUDIT_SCHEMA",
    "BRANCH_SCHEMA",
    "CONFIRMATION_ASSAY_SCHEMA",
    "PREFLIGHT_SCHEMA",
    "evaluate_model_free_roots",
    "run_confirmation_assay",
    "run_preflight",
    "score_preflight",
    "verify_assay_certificate",
]
