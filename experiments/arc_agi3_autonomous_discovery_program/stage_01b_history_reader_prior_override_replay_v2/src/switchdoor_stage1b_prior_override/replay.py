"""Nine-arm frozen L2 replay over a previously materialised belief cache."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from .bindings import prime_stage1a_binding, stage1b_v1_modules
from .config import (
    PROTOCOL_ID,
    ContractError,
    file_sha256,
    probability_pair,
    replay_arms,
    scientific_config_sha256,
    scientific_implementation_sha256,
    utc_now,
    value_sha256,
    write_json,
)
from .reader import BELIEF_ROW_SCHEMA

REPLAY_ROW_SCHEMA = "stage01b-prior-override-replay-row-v2"
REPLAY_RECEIPT_SCHEMA = "stage01b-prior-override-replay-receipt-v2"
MODEL_DEPENDENT_ARMS = frozenset(
    {
        "reader_adapted_main",
        "postfeedback_tail_masked",
        "opposite_twin_history",
        "last_factual_win_t7",
        "key_event_direction_masked",
    }
)


def _compatible_replay_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Expose the single registered seed key consumed by the frozen v1 planner."""

    return {
        "design": {
            "randomization": {
                "history_shuffle_seed": int(config["design"]["randomization"]["arm_order_seed"])
            }
        }
    }


def _row_id(history: Mapping[str, Any], arm: str) -> str:
    value = "\x1f".join(
        (
            PROTOCOL_ID,
            str(history["split"]),
            str(history["history_id"]),
            str(arm),
        )
    )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:32]


def _trace_signature(trace: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    keys = (
        "action",
        "chosen_intent",
        "state_before",
        "state_after",
        "event_kind",
        "reached_goal",
        "status",
        "belief_before",
        "belief_after",
        "candidate_evaluations",
        "selected_by",
    )
    return [{key: step.get(key) for key in keys} for step in trace]


def _branch_signature(branch: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "l2_success": bool(branch["l2_success"]),
        "l2_actions": int(branch["l2_actions"]),
        "l2_capped_cost": int(branch["l2_capped_cost"]),
        "shared_l2_action_cap": int(branch["shared_l2_action_cap"]),
        "l2_efficiency": float(branch["l2_efficiency"]),
        "first_intent": branch.get("first_intent"),
        "initial_belief": branch.get("initial_belief"),
        "final_belief": branch.get("final_belief"),
        "initial_public_state": branch.get("initial_public_state"),
        "failure_code": branch.get("failure_code"),
        "branch_events_written_to_reader_history": int(
            branch.get("branch_events_written_to_reader_history", 0)
        ),
        "trace": _trace_signature(branch.get("trace", [])),
    }


def _reference_signature(level: Mapping[str, Any]) -> dict[str, Any]:
    trace = level.get("trace")
    if not isinstance(trace, Sequence) or isinstance(trace, (str, bytes)):
        raise ContractError("history lacks a replay-bound Stage 1A L2 trace")
    return {
        "l2_success": bool(level["success"]),
        "l2_capped_cost": int(level["capped_cost"]),
        "first_intent": level.get("first_intent"),
        "trace": _trace_signature([step for step in trace if isinstance(step, Mapping)]),
    }


def _exact_replay_matches(branch: Mapping[str, Any], history: Mapping[str, Any]) -> bool:
    reference = history["l2_snapshot"].get("stage1a_reference")
    if not isinstance(reference, Mapping):
        raise ContractError("history lacks its Stage 1A L2 reference")
    expected = _reference_signature(reference)
    return (
        bool(branch["l2_success"]) == expected["l2_success"]
        and int(branch["l2_capped_cost"]) == expected["l2_capped_cost"]
        and branch.get("first_intent") == expected["first_intent"]
        and _trace_signature(branch.get("trace", [])) == expected["trace"]
    )


def _failure_branch(history: Mapping[str, Any], code: str) -> dict[str, Any]:
    """Apply the registered cap-cost penalty without fabricating a planner trace."""

    cap = int(history["l2_snapshot"]["action_cap"])
    if cap <= 0:
        raise ContractError("model-failure branch has an invalid L2 cap")
    return {
        "l2_success": False,
        "l2_actions": cap,
        "l2_capped_cost": cap,
        "shared_l2_action_cap": cap,
        "l2_efficiency": 0.0,
        "first_intent": None,
        "initial_belief": None,
        "final_belief": None,
        "initial_public_state": history["l2_snapshot"]["public_state"],
        "failure_code": code,
        "reader_calls": 0,
        "branch_events_written_to_reader_history": 0,
        "trace": [],
    }


def _run_branch(
    modules: Any,
    replay_config: Mapping[str, Any],
    history: Mapping[str, Any],
    belief: Sequence[float],
) -> dict[str, Any]:
    return dict(modules.replay.run_l2_branch(replay_config, history, belief))


def _belief(value: Mapping[str, Any], name: str) -> tuple[float, float]:
    predictions = value.get("predictions")
    prediction = predictions.get(name) if isinstance(predictions, Mapping) else None
    if not isinstance(prediction, Mapping):
        raise ContractError(f"OK belief cache row lacks {name}")
    return probability_pair(prediction.get("belief"), name=name)


def _normalise_belief_rows(
    histories: Sequence[Mapping[str, Any]],
    belief_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    histories_by_id: dict[str, Mapping[str, Any]] = {}
    for history in histories:
        history_id = history.get("history_id")
        if not isinstance(history_id, str) or not history_id or history_id in histories_by_id:
            raise ContractError("history bank contains a missing or duplicate history_id")
        histories_by_id[history_id] = history
    result: dict[str, Mapping[str, Any]] = {}
    for row in belief_rows:
        if row.get("protocol_id") != PROTOCOL_ID or row.get("schema_version") != BELIEF_ROW_SCHEMA:
            raise ContractError("belief row protocol/schema identity changed")
        history_id = str(row.get("history_id", ""))
        if history_id not in histories_by_id or history_id in result:
            raise ContractError("belief cache contains a duplicate or unregistered history")
        history = histories_by_id[history_id]
        for field in ("panel", "split", "root_id", "dyad_id", "target"):
            if row.get(field) != history.get(field):
                raise ContractError(f"belief row/history identity differs at {field}")
        if float(row.get("p_green")) != float(history.get("p_green")):
            raise ContractError("belief row/history prior differs")
        if row.get("status") not in {"OK", "MODEL_FAILURE"}:
            raise ContractError("belief row has an unregistered status")
        result[history_id] = row
    if set(result) != set(histories_by_id):
        raise ContractError("belief cache does not close the history denominator")
    return result


def _opposite_history_key(history: Mapping[str, Any]) -> tuple[str, float, str]:
    target = str(history["target"])
    return (
        str(history["root_id"]),
        float(history["p_green"]),
        "blue" if target == "green" else "green",
    )


def _row(
    history: Mapping[str, Any],
    arm: str,
    branch: Mapping[str, Any],
    *,
    status: str,
    model_output_failure: bool,
    diagnostics: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "protocol_id": PROTOCOL_ID,
        "schema_version": REPLAY_ROW_SCHEMA,
        "row_id": _row_id(history, arm),
        "history_id": history["history_id"],
        "panel": history["panel"],
        "split": history["split"],
        "root_id": history["root_id"],
        "dyad_id": history["dyad_id"],
        "factor_cell": history["factor_cell"],
        "p_green": float(history["p_green"]),
        "target": history["target"],
        "condition_id": history["condition_id"],
        "condition_role": history["condition_role"],
        "arm": arm,
        "status": status,
        "model_output_failure": bool(model_output_failure),
        **dict(branch),
        "diagnostics": dict(diagnostics),
    }


def run_history_rows(
    config: Mapping[str, Any],
    history: Mapping[str, Any],
    *,
    belief_row: Mapping[str, Any],
    opposite_belief_row: Mapping[str, Any],
    v1_base: str | Path | None = None,
    stage1a_base: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run all nine formal arms and every registered derived diagnostic."""

    prime_stage1a_binding(v1_base=v1_base, stage1a_base=stage1a_base)
    modules = stage1b_v1_modules(v1_base)
    replay_config = _compatible_replay_config(config)
    exact = probability_pair(history["l2_snapshot"]["exact_belief"], name="exact L2 belief")
    reset = probability_pair(history["l2_snapshot"]["prior"], name="reset prior")
    structured = probability_pair(
        modules.replay.structured_history_belief(history),
        name="structured history oracle",
    )
    if structured != exact:
        raise ContractError("structured history oracle differs from exact belief")

    exact_branch = _run_branch(modules, replay_config, history, exact)
    reset_branch = _run_branch(modules, replay_config, history, reset)
    structured_branch = _run_branch(modules, replay_config, history, structured)
    flipped = (exact[1], exact[0])
    flipped_branch = _run_branch(modules, replay_config, history, flipped)
    exact_match = _exact_replay_matches(exact_branch, history)
    common = {
        "prefix_event_count": int(history["prefixes"]["p3_l2_start_full"]["length"]),
        "source_stage1a_row_id": history["source_stage1a_row_id"],
        "reader_branch_history_writeback": False,
    }

    current_ok = belief_row.get("status") == "OK"
    current_failure = belief_row.get("failure")
    derived: dict[str, Any]
    model_beliefs: dict[str, tuple[float, float]] = {}
    if current_ok:
        model_beliefs = {
            "reader_adapted_main": _belief(belief_row, "main_p3"),
            "postfeedback_tail_masked": _belief(belief_row, "postfeedback_tail_masked"),
            "last_factual_win_t7": _belief(belief_row, "last_factual_win_t7"),
            "key_event_direction_masked": _belief(belief_row, "key_event_direction_masked"),
        }
        p2_belief = _belief(belief_row, "p2_causal_cut")
        p2_branch = _run_branch(modules, replay_config, history, p2_belief)
        loso_values = belief_row.get("loso_beliefs")
        if not isinstance(loso_values, Mapping) or len(loso_values) != 5:
            raise ContractError("OK belief row lacks five LOSO beliefs")
        loso = {}
        for dropped, value in sorted(loso_values.items(), key=lambda item: int(item[0])):
            pair = probability_pair(value, name=f"LOSO drop {dropped}")
            branch = _run_branch(modules, replay_config, history, pair)
            loso[str(dropped)] = {
                "belief": list(pair),
                "first_intent": branch["first_intent"],
                "l2_success": branch["l2_success"],
                "l2_capped_cost": branch["l2_capped_cost"],
                "l2_efficiency": branch["l2_efficiency"],
            }
        derived = {
            "p2_status": "OK",
            "p2_belief": list(p2_belief),
            "p2_first_intent": p2_branch["first_intent"],
            "p2_l2_efficiency": p2_branch["l2_efficiency"],
            "loso": loso,
        }
    else:
        failure = _failure_branch(history, "MODEL_OUTPUT_FAILURE")
        derived = {
            "p2_status": "MODEL_FAILURE",
            "p2_belief": None,
            "p2_first_intent": None,
            "p2_l2_efficiency": 0.0,
            "loso": {
                str(seed): {
                    "belief": None,
                    "first_intent": None,
                    "l2_success": False,
                    "l2_capped_cost": failure["l2_capped_cost"],
                    "l2_efficiency": 0.0,
                }
                for seed in config["upstream"]["reader_adoption"]["seeds"]
            },
        }

    if current_ok and opposite_belief_row.get("status") == "OK":
        model_beliefs["opposite_twin_history"] = _belief(opposite_belief_row, "main_p3")
        opposite_failure = False
    else:
        opposite_failure = True
    common["actual_planner_branch_executions_for_history"] = (
        4 + (10 if current_ok else 0) + (1 if current_ok and not opposite_failure else 0)
    )

    rows: list[dict[str, Any]] = []
    for arm in replay_arms(config):
        diagnostics = {**common, "belief_source": arm}
        model_failure = False
        status = "OK"
        if arm == "exact_belief_replay":
            branch = exact_branch
            diagnostics.update(
                {
                    "stage1a_exact_replay_match": exact_match,
                    "exact_flipped_belief": list(flipped),
                    "exact_flipped_first_intent": flipped_branch["first_intent"],
                    "exact_flipped_l2_efficiency": flipped_branch["l2_efficiency"],
                }
            )
        elif arm == "level_reset_prior_only":
            branch = reset_branch
        elif arm == "structured_history_oracle":
            branch = structured_branch
        elif arm == "reader_computed_but_blocked":
            branch = dict(reset_branch)
            diagnostics.update(
                {
                    "computed_reader_status": belief_row.get("status"),
                    "computed_reader_model_failure": not current_ok,
                    "computed_reader_belief": (
                        None if not current_ok else list(model_beliefs["reader_adapted_main"])
                    ),
                    "planner_received_belief": list(reset),
                    "model_failure": current_failure if not current_ok else None,
                }
            )
        elif arm in MODEL_DEPENDENT_ARMS:
            model_failure = (not current_ok) or (
                arm == "opposite_twin_history" and opposite_failure
            )
            if model_failure:
                status = "MODEL_FAILURE"
                branch = _failure_branch(history, "MODEL_OUTPUT_FAILURE")
                diagnostics["model_failure"] = (
                    current_failure if not current_ok else opposite_belief_row.get("failure")
                )
            else:
                belief = model_beliefs[arm]
                branch = _run_branch(modules, replay_config, history, belief)
                diagnostics["planner_received_belief"] = list(belief)
                if arm == "reader_adapted_main":
                    diagnostics.update(
                        {
                            **derived,
                            "exact_first_intent": exact_branch["first_intent"],
                            "main_per_seed": belief_row["main_per_seed"],
                        }
                    )
        else:
            raise ContractError(f"unimplemented replay arm: {arm}")
        rows.append(
            _row(
                history,
                arm,
                branch,
                status=status,
                model_output_failure=model_failure,
                diagnostics=diagnostics,
            )
        )
    return rows


def iter_registered_rows(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    belief_rows: Sequence[Mapping[str, Any]],
    *,
    v1_base: str | Path | None = None,
    stage1a_base: str | Path | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
) -> Iterable[dict[str, Any]]:
    if shard_count <= 0 or not 0 <= shard_index < shard_count:
        raise ContractError("invalid replay shard index/count")
    belief_by_history = _normalise_belief_rows(histories, belief_rows)
    history_by_key: dict[tuple[str, float, str], Mapping[str, Any]] = {}
    for history in histories:
        key = str(history["root_id"]), float(history["p_green"]), str(history["target"])
        if key in history_by_key:
            raise ContractError("duplicate history prior-target cell")
        history_by_key[key] = history
    ordered = sorted(
        histories,
        key=lambda value: (
            str(value["root_id"]),
            float(value["p_green"]),
            str(value["target"]),
        ),
    )
    for index, history in enumerate(ordered):
        if index % shard_count != shard_index:
            continue
        opposite = history_by_key.get(_opposite_history_key(history))
        if opposite is None:
            raise ContractError("history lacks its registered opposite target twin")
        yield from run_history_rows(
            config,
            history,
            belief_row=belief_by_history[str(history["history_id"])],
            opposite_belief_row=belief_by_history[str(opposite["history_id"])],
            v1_base=v1_base,
            stage1a_base=stage1a_base,
        )


def _open_text(path: Path, mode: str) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, mode, encoding="utf-8")
    return path.open(mode, encoding="utf-8")


def _atomic_rows(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ContractError(f"refusing to overwrite replay rows: {path}")
    suffix = ".tmp.gz" if path.suffix == ".gz" else ".tmp"
    descriptor, name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=suffix, dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    count = 0
    try:
        with _open_text(temporary, "wt") as handle:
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
                count += 1
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise ContractError(f"refusing to overwrite replay rows: {path}") from error
    finally:
        if temporary.exists():
            temporary.unlink()
    return count


def write_replay_rows(
    config: Mapping[str, Any],
    rows: Iterable[Mapping[str, Any]],
    *,
    destination: str | Path,
    history_bank_sha256: str,
    belief_cache_sha256: str,
    shard_index: int = 0,
    shard_count: int = 1,
    receipt_path: str | Path | None = None,
    stage1a_base: str | Path | None = None,
    v1_base: str | Path | None = None,
    split: str = "confirmation",
    formal: bool = True,
) -> dict[str, Any]:
    if split not in {"dry_run", "confirmation"}:
        raise ContractError(f"replay receipt rejects split: {split}")
    if formal != (split == "confirmation"):
        raise ContractError("only confirmation replay may be marked formal")
    if (
        isinstance(shard_index, bool)
        or not isinstance(shard_index, int)
        or isinstance(shard_count, bool)
        or not isinstance(shard_count, int)
        or shard_count <= 0
        or shard_index not in range(shard_count)
    ):
        raise ContractError("replay shard index/count is invalid")
    for name, digest in (
        ("history_bank_sha256", history_bank_sha256),
        ("belief_cache_sha256", belief_cache_sha256),
    ):
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ContractError(f"{name} is not a lowercase SHA-256")
    path = Path(destination)
    receipt_destination = (
        Path(receipt_path)
        if receipt_path is not None
        else path.with_name(path.name + ".receipt.json")
    )
    if path.exists() or receipt_destination.exists():
        raise ContractError(
            f"refusing to overwrite replay rows or receipt: {path}, {receipt_destination}"
        )
    count = _atomic_rows(path, rows)
    receipt = {
        "receipt_schema": REPLAY_RECEIPT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "stage1a_identity": dict(
            stage1b_v1_modules(v1_base).bindings.stage1a_identity(stage1a_base)
        ),
        "created_at_utc": utc_now(),
        "split": split,
        "formal": bool(formal),
        "shard_index": int(shard_index),
        "shard_count": int(shard_count),
        "rows": count,
        "history_bank_sha256": history_bank_sha256,
        "belief_cache_sha256": belief_cache_sha256,
        "replay_rows_sha256": file_sha256(path),
        "reader_inference_during_replay": False,
    }
    receipt["receipt_sha256"] = value_sha256(receipt)
    try:
        write_json(receipt_destination, receipt)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return {**receipt, "path": str(path), "receipt_path": str(receipt_destination)}


def read_replay_rows(paths: Sequence[str | Path] | str | Path) -> list[dict[str, Any]]:
    values = [paths] if isinstance(paths, (str, Path)) else list(paths)
    result: list[dict[str, Any]] = []
    for value in values:
        path = Path(value)
        try:
            with _open_text(path, "rt") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ContractError(f"non-object replay row at {path}:{line_number}")
                    result.append(row)
        except json.JSONDecodeError as error:
            raise ContractError(f"invalid replay JSON at {path}:{line_number}") from error
    return result


def _planner_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "l2_success",
        "l2_actions",
        "l2_capped_cost",
        "shared_l2_action_cap",
        "l2_efficiency",
        "first_intent",
        "initial_belief",
        "final_belief",
        "initial_public_state",
        "failure_code",
        "branch_events_written_to_reader_history",
        "trace",
    )
    return {key: row.get(key) for key in keys}


def _assert_equal(expected: Any, observed: Any, *, path: str) -> None:
    if isinstance(expected, Mapping):
        if not isinstance(observed, Mapping) or set(expected) != set(observed):
            raise ContractError(f"replay value shape differs at {path}")
        for key, value in expected.items():
            _assert_equal(value, observed[key], path=f"{path}.{key}")
        return
    if isinstance(expected, Sequence) and not isinstance(expected, (str, bytes)):
        if (
            not isinstance(observed, Sequence)
            or isinstance(observed, (str, bytes))
            or len(expected) != len(observed)
        ):
            raise ContractError(f"replay sequence differs at {path}")
        for index, (left, right) in enumerate(zip(expected, observed, strict=True)):
            _assert_equal(left, right, path=f"{path}[{index}]")
        return
    if isinstance(expected, float):
        try:
            value = float(observed)
        except (TypeError, ValueError) as error:
            raise ContractError(f"replay numeric type differs at {path}") from error
        if not math.isfinite(value) or not math.isclose(
            expected, value, rel_tol=1e-7, abs_tol=1e-8
        ):
            raise ContractError(f"replay numeric value differs at {path}")
        return
    if expected != observed:
        raise ContractError(f"replay value differs at {path}")


def verify_replay_rows(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    belief_rows: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    v1_base: str | Path | None = None,
    stage1a_base: str | Path | None = None,
    recompute_planner: bool = True,
) -> dict[str, Any]:
    """Fail closed on grid, cost, parity, blocked identity, or stored branch drift."""

    arms = replay_arms(config)
    expected_count = len(histories) * len(arms)
    if len(rows) != expected_count:
        raise ContractError(
            f"replay denominator changed: expected {expected_count}, got {len(rows)}"
        )
    history_by_id = {str(history["history_id"]): history for history in histories}
    belief_by_id = _normalise_belief_rows(histories, belief_rows)
    history_by_condition = {
        (str(history["root_id"]), float(history["p_green"]), str(history["target"])): history
        for history in histories
    }
    observed: dict[tuple[str, str], Mapping[str, Any]] = {}
    row_ids: set[str] = set()
    for row in rows:
        if row.get("protocol_id") != PROTOCOL_ID or row.get("schema_version") != REPLAY_ROW_SCHEMA:
            raise ContractError("replay row protocol/schema identity changed")
        history_id, arm = str(row.get("history_id", "")), str(row.get("arm", ""))
        history = history_by_id.get(history_id)
        key = history_id, arm
        if history is None or arm not in arms or key in observed:
            raise ContractError("replay row is duplicate or unregistered")
        if row.get("row_id") != _row_id(history, arm) or row["row_id"] in row_ids:
            raise ContractError("replay row identity changed or duplicated")
        row_ids.add(str(row["row_id"]))
        for field in ("panel", "split", "root_id", "dyad_id", "target", "factor_cell"):
            if row.get(field) != history.get(field):
                raise ContractError(f"replay row/history binding differs at {field}")
        cap, cost = int(row["shared_l2_action_cap"]), int(row["l2_capped_cost"])
        if cap <= 0 or not 0 <= cost <= cap:
            raise ContractError("replay row has an invalid cost/cap")
        expected_efficiency = 1.0 - cost / cap
        if not math.isclose(
            float(row["l2_efficiency"]),
            expected_efficiency,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ContractError("replay efficiency is not recomputed from capped cost")
        if int(row.get("branch_events_written_to_reader_history", -1)) != 0:
            raise ContractError("a replay branch wrote back into reader history")
        if row.get("status") == "MODEL_FAILURE":
            if (
                arm not in MODEL_DEPENDENT_ARMS
                or row.get("model_output_failure") is not True
                or cost != cap
                or float(row["l2_efficiency"]) != 0.0
                or row.get("first_intent") is not None
                or row.get("initial_belief") is not None
                or row.get("trace") != []
            ):
                raise ContractError("MODEL_FAILURE replay penalty is malformed")
        elif row.get("status") != "OK":
            raise ContractError("replay row status is outside OK/MODEL_FAILURE")
        observed[key] = row
    expected_keys = {(history_id, arm) for history_id in history_by_id for arm in arms}
    if set(observed) != expected_keys:
        raise ContractError("replay rows do not close the registered grid")
    for history_id, history in history_by_id.items():
        counts = {
            int(
                observed[(history_id, arm)]["diagnostics"][
                    "actual_planner_branch_executions_for_history"
                ]
            )
            for arm in arms
        }
        if len(counts) != 1:
            raise ContractError("actual planner execution count differs across one history")
        current_ok = belief_by_id[history_id].get("status") == "OK"
        opposite = history_by_condition.get(_opposite_history_key(history))
        if opposite is None:
            raise ContractError("history lacks its opposite twin during replay verification")
        opposite_ok = belief_by_id[str(opposite["history_id"])].get("status") == "OK"
        expected_executions = (
            4 + (10 if current_ok else 0) + (1 if current_ok and opposite_ok else 0)
        )
        if counts != {expected_executions}:
            raise ContractError("actual planner execution count is inconsistent with cache status")
        reset = observed[(history_id, "level_reset_prior_only")]
        blocked = observed[(history_id, "reader_computed_but_blocked")]
        _assert_equal(
            _planner_fields(reset),
            _planner_fields(blocked),
            path=f"blocked[{history_id}]",
        )
        exact = observed[(history_id, "exact_belief_replay")]
        if exact["diagnostics"].get("stage1a_exact_replay_match") is not True:
            raise ContractError("exact replay parity failed")
        oracle = observed[(history_id, "structured_history_oracle")]
        _assert_equal(
            _planner_fields(exact),
            _planner_fields(oracle),
            path=f"oracle[{history_id}]",
        )
    if recompute_planner:
        expected = list(
            iter_registered_rows(
                config,
                histories,
                belief_rows,
                v1_base=v1_base,
                stage1a_base=stage1a_base,
            )
        )
        expected_by_id = {str(row["row_id"]): row for row in expected}
        if set(expected_by_id) != row_ids:
            raise ContractError("full replay recomputation grid differs")
        for row in rows:
            candidate = expected_by_id[str(row["row_id"])]
            _assert_equal(candidate, row, path=f"row[{row['row_id']}]")
    return {
        "check_id": "full_registered_replay_verification",
        "status": "PASS",
        "rows": len(rows),
        "histories": len(histories),
        "arms": len(arms),
        "planner_recomputed": bool(recompute_planner),
        "numeric_tolerance": {"relative": 1e-7, "absolute": 1e-8},
    }


__all__ = [
    "MODEL_DEPENDENT_ARMS",
    "REPLAY_RECEIPT_SCHEMA",
    "REPLAY_ROW_SCHEMA",
    "iter_registered_rows",
    "read_replay_rows",
    "run_history_rows",
    "verify_replay_rows",
    "write_replay_rows",
]
