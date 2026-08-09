from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from . import PROTOCOL_ID
from .common import ContractError, read_json, read_jsonl, sha256_json, write_jsonl
from .data import _assert_public_safe
from .domain import ACTION_ORDER

CONTROL_ORDER = ("current_repeat", "action_shuffled", "cross_rule_history")
CROSS_RULE_DONOR = {"C0": "C3", "C1": "C2", "C2": "C1", "C3": "C0"}
ACTION_NAMES = tuple(action.value for action in ACTION_ORDER)


def _indexes(
    data_root: Path, split: str
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[tuple[str, str, str, str], str],
]:
    public_rows = read_jsonl(data_root / "tasks" / f"{split}.jsonl")
    private_rows = read_jsonl(data_root / "private" / f"{split}.jsonl")
    public = {str(row["sample_id"]): row for row in public_rows}
    private = {str(row["sample_id"]): row for row in private_rows}
    if (
        len(public) != len(public_rows)
        or len(private) != len(private_rows)
        or set(public) != set(private)
    ):
        raise ContractError("control panel public/private identities differ")
    identity: dict[tuple[str, str, str, str], str] = {}
    for sample_id, row in private.items():
        key = (
            str(row["root_id"]),
            str(row["role"]),
            str(row["gold_rule_id"]),
            str(row["decision_type"]),
        )
        if key in identity:
            raise ContractError("control donor identity is duplicated")
        identity[key] = sample_id
    return public, private, identity


def _derangement(sample_id: str) -> dict[str, str]:
    offset = 1 + int(sha256_json({"sample_id": sample_id})[:8], 16) % 4
    return {
        label: ACTION_NAMES[(index + offset) % len(ACTION_NAMES)]
        for index, label in enumerate(ACTION_NAMES)
    }


def build_control_plans(
    data_dir: str | Path,
    split: str,
    output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic, full-denominator intervention plans.

    Plans describe only what the runtime must substitute.  They do not assume a
    tensor store or model API.  In particular, ``action_shuffled`` permutes the
    five *predicted branch latents across their action labels*; it never shuffles
    the observed query actions.
    """

    root = Path(data_dir)
    receipt = read_json(root / "receipt.json")
    if receipt.get("protocol_id") != PROTOCOL_ID:
        raise ContractError("control data protocol differs")
    if split not in receipt.get("split_root_counts", {}):
        raise ContractError(f"control split is unavailable: {split}")
    public, private, identity = _indexes(root, split)
    rows: list[dict[str, Any]] = []
    for sample_id in sorted(public):
        task = public[sample_id]
        label = private[sample_id]
        current_frame_id = str(task["query"]["frame_ids"][-1])
        identity_map = {action: action for action in ACTION_NAMES}
        rows.append(
            {
                "schema_version": 1,
                "protocol_id": PROTOCOL_ID,
                "sample_id": sample_id,
                "split": split,
                "control": "current_repeat",
                "support_donor_sample_id": sample_id,
                "support_frame_ids": list(task["support"]["frame_ids"]),
                "branch_source": {
                    action: {"kind": "observed_query_frame", "frame_id": current_frame_id}
                    for action in ACTION_NAMES
                },
                "branch_action_source_map": identity_map,
            }
        )
        rows.append(
            {
                "schema_version": 1,
                "protocol_id": PROTOCOL_ID,
                "sample_id": sample_id,
                "split": split,
                "control": "action_shuffled",
                "support_donor_sample_id": sample_id,
                "support_frame_ids": list(task["support"]["frame_ids"]),
                "branch_source": {
                    action: {"kind": "predicted_action_branch"} for action in ACTION_NAMES
                },
                "branch_action_source_map": _derangement(sample_id),
            }
        )
        donor_rule = CROSS_RULE_DONOR[str(label["gold_rule_id"])]
        donor_key = (
            str(label["root_id"]),
            str(label["role"]),
            donor_rule,
            str(label["decision_type"]),
        )
        try:
            donor_id = identity[donor_key]
        except KeyError as exc:
            raise ContractError("cross-rule support donor is missing") from exc
        donor = public[donor_id]
        rows.append(
            {
                "schema_version": 1,
                "protocol_id": PROTOCOL_ID,
                "sample_id": sample_id,
                "split": split,
                "control": "cross_rule_history",
                "support_donor_sample_id": donor_id,
                "support_frame_ids": list(donor["support"]["frame_ids"]),
                "branch_source": {
                    action: {"kind": "predicted_action_branch"} for action in ACTION_NAMES
                },
                "branch_action_source_map": identity_map,
            }
        )
    audit_control_plans(root, split, rows=rows)
    if output_path is not None:
        write_jsonl(output_path, rows)
    return rows


def apply_control(
    public_task: Mapping[str, Any], plan: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply only the history substitution and return a separate branch plan."""

    if str(public_task.get("sample_id")) != str(plan.get("sample_id")):
        raise ContractError("control plan is bound to a different sample")
    transformed = deepcopy(dict(public_task))
    if plan.get("control") == "cross_rule_history":
        transformed["support"]["frame_ids"] = list(plan["support_frame_ids"])
    elif plan.get("control") not in {"current_repeat", "action_shuffled"}:
        raise ContractError("unknown control")
    _assert_public_safe(transformed)
    branch_plan = {
        "branch_source": deepcopy(plan["branch_source"]),
        "branch_action_source_map": dict(plan["branch_action_source_map"]),
    }
    return transformed, branch_plan


def audit_control_plans(
    data_dir: str | Path,
    split: str,
    *,
    rows: Sequence[Mapping[str, Any]] | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    if (rows is None) == (path is None):
        raise ValueError("supply exactly one of rows or path")
    plans = list(rows) if rows is not None else read_jsonl(path)  # type: ignore[arg-type]
    root = Path(data_dir)
    public, private, identity = _indexes(root, split)
    by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in plans:
        if row.get("protocol_id") != PROTOCOL_ID or row.get("split") != split:
            raise ContractError("control row protocol or split differs")
        key = (str(row.get("sample_id")), str(row.get("control")))
        if key in by_key:
            raise ContractError("control plan contains duplicate rows")
        by_key[key] = row
    expected = {(sample_id, control) for sample_id in public for control in CONTROL_ORDER}
    if set(by_key) != expected:
        raise ContractError("control plan does not preserve the fixed sample denominator")
    for sample_id, task in public.items():
        label = private[sample_id]
        current = str(task["query"]["frame_ids"][-1])
        repeat = by_key[(sample_id, "current_repeat")]
        if (
            repeat.get("support_donor_sample_id") != sample_id
            or repeat.get("support_frame_ids") != task["support"]["frame_ids"]
            or set(repeat.get("branch_source", {})) != set(ACTION_NAMES)
            or any(
                source != {"kind": "observed_query_frame", "frame_id": current}
                for source in repeat["branch_source"].values()
            )
        ):
            raise ContractError("current-repeat plan changes more than branch values")
        shuffled = by_key[(sample_id, "action_shuffled")]
        permutation = shuffled.get("branch_action_source_map")
        if (
            shuffled.get("support_frame_ids") != task["support"]["frame_ids"]
            or not isinstance(permutation, Mapping)
            or set(permutation) != set(ACTION_NAMES)
            or set(permutation.values()) != set(ACTION_NAMES)
            or any(permutation[action] == action for action in ACTION_NAMES)
        ):
            raise ContractError("action-shuffled plan is not a branch-label derangement")
        donor_rule = CROSS_RULE_DONOR[str(label["gold_rule_id"])]
        donor_id = identity[
            (
                str(label["root_id"]),
                str(label["role"]),
                donor_rule,
                str(label["decision_type"]),
            )
        ]
        cross = by_key[(sample_id, "cross_rule_history")]
        if (
            cross.get("support_donor_sample_id") != donor_id
            or cross.get("support_frame_ids") != public[donor_id]["support"]["frame_ids"]
            or cross.get("support_frame_ids") == task["support"]["frame_ids"]
            or cross.get("branch_action_source_map")
            != {action: action for action in ACTION_NAMES}
        ):
            raise ContractError("cross-rule control does not replace exactly the support")
        transformed, _ = apply_control(task, cross)
        if (
            transformed["query"] != task["query"]
            or transformed["objective"] != task["objective"]
            or transformed["candidate_actions"] != task["candidate_actions"]
        ):
            raise ContractError("cross-rule control changes recipient query or target task")
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "status": "pass",
        "split": split,
        "samples": len(public),
        "rows": len(plans),
        "controls": list(CONTROL_ORDER),
        "observed_query_actions_shuffled": False,
        "performance_gate": None,
    }


__all__ = [
    "CONTROL_ORDER",
    "CROSS_RULE_DONOR",
    "apply_control",
    "audit_control_plans",
    "build_control_plans",
]
