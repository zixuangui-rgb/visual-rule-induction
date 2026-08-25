"""Registered scientific configuration and small identity helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROTOCOL_ID = "arc-agi3-stage01b-history-reader-prior-override-replay-v2"
SCHEMA_VERSION = "2.0"
PANEL = "prior_override_balanced"
SPLITS = ("preflight", "dry_run", "confirmation")
PRIORS = (0.1, 0.9)
TARGETS = ("green", "blue")
PREFIXES = ("p2_causal_cut", "p3_l2_start_full")
MODEL_SEEDS = (2026081431, 2026081432, 2026081433, 2026081434, 2026081435)
FORMAL_CONFIG_FILE_SHA256 = "cd443656ca969bf8abaa0ec41fe796356fc9daf3022a19572321a7e7c72710ea"
NO_PROTOCOL_DEVIATION = {
    "deviation_id": "NONE",
    "description": "No protocol deviation recorded.",
}


class ContractError(RuntimeError):
    """A registered identity or scientific-validity contract was violated."""


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def canonical_config_path() -> Path:
    return experiment_root() / "config" / "experiment.json"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def parse_utc(value: object, *, name: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{name} must be a non-empty timestamp")
    try:
        result = datetime.fromisoformat(value)
    except ValueError as error:
        raise ContractError(f"{name} is not an ISO timestamp") from error
    if result.tzinfo is None:
        raise ContractError(f"{name} must include a timezone")
    return result.astimezone(UTC)


def has_real_protocol_deviation(value: object) -> bool:
    """Return false only for the single canonical no-deviation sentinel."""

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return True
    rows = list(value)
    return not (
        len(rows) == 1 and isinstance(rows[0], Mapping) and dict(rows[0]) == NO_PROTOCOL_DEVIATION
    )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(token: str) -> Any:
    raise ContractError(f"non-finite JSON constant: {token}")


def read_json(path: str | Path) -> Any:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            return json.load(
                handle,
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot read JSON artifact: {path}") from error


def canonical_json_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ContractError("value is not finite canonical JSON") from error


def value_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: str | Path, value: object) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def stable_domain_seed(seed: int, *parts: object) -> int:
    return int.from_bytes(
        hashlib.sha256(canonical_json_bytes([int(seed), *parts])).digest()[:8],
        "big",
        signed=False,
    )


def probability_pair(value: Sequence[float], *, name: str = "belief") -> tuple[float, float]:
    if isinstance(value, (str, bytes)) or len(value) != 2:
        raise ContractError(f"{name} must contain two probabilities")
    pair = float(value[0]), float(value[1])
    if any(not math.isfinite(item) or item < 0.0 for item in pair) or not math.isclose(
        sum(pair), 1.0, rel_tol=0.0, abs_tol=1e-7
    ):
        raise ContractError(f"{name} must be finite, non-negative and sum to one")
    return pair


def factor_cells(config: Mapping[str, Any]) -> tuple[tuple[str, str, str], ...]:
    factors = config["design"]["factors"]
    return tuple(
        (str(topology), str(probe), str(button))
        for topology in factors["topology"]
        for probe in factors["probe_cost_direction"]
        for button in factors["button_position"]
    )


def split_root_count(config: Mapping[str, Any], split: str) -> int:
    if split not in SPLITS:
        raise ContractError(f"unregistered split: {split}")
    return int(config["design"]["splits"][split]["independent_root_dyad_count"])


def split_roots_per_cell(config: Mapping[str, Any], split: str) -> int:
    if split not in SPLITS:
        raise ContractError(f"unregistered split: {split}")
    return int(config["design"]["splits"][split]["independent_root_dyads_per_factor_cell"])


def replay_arms(config: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(str(value) for value in config["replay"]["arms"])


def condition_id(p_green: float, target: str) -> str:
    prior = float(p_green)
    if prior not in PRIORS or target not in TARGETS:
        raise ContractError("unregistered prior/target condition")
    return f"p{prior:.1f}_target_{target}"


def condition_role(p_green: float, target: str) -> str:
    key = condition_id(p_green, target)
    expected = {
        "p0.1_target_green": "prior_conflict",
        "p0.1_target_blue": "prior_consistent",
        "p0.9_target_green": "prior_consistent",
        "p0.9_target_blue": "prior_conflict",
    }
    return expected[key]


def natural_condition_weight(config: Mapping[str, Any], p_green: float, target: str) -> float:
    key = condition_id(p_green, target)
    return float(
        config["statistics"]["condition_estimands"]["natural_prior_risk"]["condition_weights"][key]
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _validate(config: Mapping[str, Any]) -> None:
    _require(config.get("protocol_id") == PROTOCOL_ID, "protocol identity changed")
    _require(config.get("schema_version") == SCHEMA_VERSION, "schema identity changed")
    panel = config.get("design", {}).get("panel", {})
    _require(panel.get("name") == PANEL, "panel identity changed")
    _require(
        tuple(float(value) for value in panel.get("priors_p_green", ())) == PRIORS,
        "prior grid changed",
    )
    _require(tuple(panel.get("targets", ())) == TARGETS, "target grid changed")
    _require(panel.get("complete_grid_per_root") is True, "each root requires all four cells")
    expected_roles = {
        condition_id(prior, target): condition_role(prior, target)
        for prior in PRIORS
        for target in TARGETS
    }
    _require(panel.get("conditions") == expected_roles, "condition roles changed")

    splits = config.get("design", {}).get("splits", {})
    _require(tuple(splits) == SPLITS, "split order or identity changed")
    registered_splits = {
        "preflight": (288, 8, 2026082511),
        "dry_run": (36, 1, 2026082512),
        "confirmation": (1152, 32, 2026082513),
    }
    for name, expected in registered_splits.items():
        value = splits[name]
        observed = (
            int(value["independent_root_dyad_count"]),
            int(value["independent_root_dyads_per_factor_cell"]),
            int(value["generation_seed"]),
        )
        _require(
            observed == expected and observed[0] == 36 * observed[1],
            f"registered {name} design changed",
        )
    _require(
        splits["preflight"].get("learned_model_calls_allowed") is False,
        "preflight must remain model-free",
    )
    generator = config["design"]["generator"]
    for key in (
        "all_emitted_valid_roots_are_included",
        "headroom_based_root_filtering",
        "reader_based_root_filtering",
        "outcome_based_redraw_or_replenishment",
    ):
        expected = key == "all_emitted_valid_roots_are_included"
        _require(generator.get(key) is expected, f"generator inclusion contract changed: {key}")
    cells = factor_cells(config)
    _require(len(cells) == len(set(cells)) == 36, "factor grid must contain 36 cells")

    seeds = tuple(int(value) for value in config["upstream"]["reader_adoption"]["seeds"])
    _require(seeds == MODEL_SEEDS, "frozen reader seed order changed")
    _require(
        config["upstream"]["reader_adoption"].get("source_family") == "adapted",
        "v2 may adopt only the frozen adapted family",
    )
    _require(
        config["upstream"]["reader_adoption"].get("no_parameter_or_temperature_mutation") is True,
        "reader parameters and temperatures must remain unchanged",
    )
    _require(
        config["history"].get("reader_branch_events_write_back_to_history") is False,
        "branch events cannot enter reader history",
    )
    _require(config["reader"].get("read_once_at_l2_start") is True, "reader must remain read-once")

    required_arms = (
        "exact_belief_replay",
        "reader_adapted_main",
        "level_reset_prior_only",
        "structured_history_oracle",
        "reader_computed_but_blocked",
        "postfeedback_tail_masked",
        "opposite_twin_history",
        "last_factual_win_t7",
        "key_event_direction_masked",
    )
    _require(replay_arms(config) == required_arms, "replay arm order or identity changed")
    _require(
        config["replay"].get("blocked_arm_rowwise_identity_with") == "level_reset_prior_only",
        "blocked control changed",
    )

    views = config["statistics"]["condition_estimands"]
    _require(
        tuple(views["prior_conflict"]["conditions"]) == ("p0.1_target_green", "p0.9_target_blue"),
        "conflict view changed",
    )
    _require(
        tuple(float(value) for value in views["prior_conflict"]["within_root_weights"])
        == (0.5, 0.5),
        "conflict weights changed",
    )
    _require(
        tuple(views["prior_consistent"]["conditions"]) == ("p0.1_target_blue", "p0.9_target_green"),
        "consistent view changed",
    )
    _require(
        tuple(float(value) for value in views["prior_consistent"]["within_root_weights"])
        == (0.5, 0.5),
        "consistent weights changed",
    )
    natural = {
        condition_id(prior, target): natural_condition_weight(config, prior, target)
        for prior in PRIORS
        for target in TARGETS
    }
    _require(
        natural
        == {
            "p0.1_target_green": 0.05,
            "p0.1_target_blue": 0.45,
            "p0.9_target_green": 0.45,
            "p0.9_target_blue": 0.05,
        }
        and math.isclose(sum(natural.values()), 1.0),
        "natural weights changed",
    )
    bootstrap = config["statistics"]["bootstrap"]
    _require(
        (int(bootstrap["replicates"]), int(bootstrap["seed"]), float(bootstrap["confidence_level"]))
        == (20000, 2026082591, 0.95),
        "root bootstrap changed",
    )
    _require(bootstrap.get("unit") == "complete root dyad", "bootstrap unit changed")

    preflight = config["decision"]["preflight_assay"]
    _require(
        preflight.get("learned_model_calls_required") == 0, "preflight model-call count changed"
    )
    _require(
        float(preflight["exact_minus_reset_conflict_efficiency_point_min"]) == 0.04,
        "preflight point headroom changed",
    )
    _require(
        float(preflight["exact_minus_reset_conflict_efficiency_ci_lower_strictly_above"]) == 0.02,
        "preflight CI headroom changed",
    )
    reader = config["decision"]["reader"]
    expected_reader = {
        "conflict_reader_minus_exact_point_min": -0.01,
        "conflict_reader_minus_exact_ci_lower_min": -0.02,
        "conflict_reader_minus_reset_point_min": 0.02,
        "conflict_reader_minus_reset_ci_lower_strictly_above": 0.0,
        "conflict_reader_exact_first_intent_agreement_point_min": 0.95,
        "conflict_reader_exact_first_intent_agreement_ci_lower_min": 0.9,
        "consistent_reader_minus_exact_point_min": -0.01,
        "consistent_reader_minus_exact_ci_lower_min": -0.02,
        "consistent_reader_exact_first_intent_agreement_point_min": 0.95,
        "consistent_reader_exact_first_intent_agreement_ci_lower_min": 0.9,
        "p2_exact_first_intent_agreement_point_min": 0.95,
        "p2_exact_first_intent_agreement_ci_lower_min": 0.9,
        "tail_exact_first_intent_agreement_point_min": 0.95,
        "tail_exact_first_intent_agreement_ci_lower_min": 0.9,
        "opposite_history_route_flip_point_min": 0.95,
        "opposite_history_route_flip_ci_lower_min": 0.9,
    }
    _require(
        all(float(reader[key]) == expected for key, expected in expected_reader.items()),
        "reader decision thresholds changed",
    )
    _require(
        reader.get("main_failure_adjudication")
        == {
            "comparison_direction": "greater_or_equal",
            "negative_if_any_failed_main_gate_ci_upper_strictly_below": ("that_gate_point_min"),
            "non_main_prediction_failure_is_not_main_reader_failure": True,
            "non_main_prediction_failure_state": "VALID_INCONCLUSIVE",
            "otherwise_failed_main_gate_state": "VALID_INCONCLUSIVE",
            "clear_negative_state": "VALID_NEGATIVE_FROZEN_READER",
        },
        "reader terminal-state adjudication changed",
    )
    upstream_t7 = config["decision"]["upstream_t7"]
    _require(
        upstream_t7
        == {
            "gate_view": "conflict_equal",
            "fresh_win_target_accuracy_point_min": 0.95,
            "fresh_win_target_accuracy_ci_lower_min": 0.9,
            "failure_requires_independent_last_win_provenance": True,
            "other_reader_prediction_failure_is_not_upstream_t7_failure": True,
            "unattributable_control_state_when_main_is_not_clearly_negative": (
                "VALID_INCONCLUSIVE"
            ),
            "failure_state": "ASSAY_INDETERMINATE_UPSTREAM_T7",
        },
        "upstream T7 gate view, thresholds or provenance rule changed",
    )
    _require(
        config["decision"].get("loso_diagnostic")
        == {
            "conflict_reader_minus_exact_reference_point": -0.02,
            "qualification_gate": False,
            "flag_when_any_seed_is_below_reference": "LOSO_FRAGILITY_ON_V2",
            "orthogonal_to_final_run_state": True,
            "consequence": (
                "report five-seed leave-one-out fragility without relabeling the frozen "
                "five-reader ensemble as negative or blocking replay qualification"
            ),
        },
        "LOSO diagnostic contract changed",
    )
    _require(
        tuple(config["decision"].get("states_in_priority_order", ()))
        == (
            "CONTRACT_INVALID",
            "PREFLIGHT_ASSAY_NOT_FALSIFIABLE",
            "ASSAY_INDETERMINATE_NO_BELIEF_HEADROOM",
            "ASSAY_INDETERMINATE_UPSTREAM_T7",
            "VALID_CAUSAL_OR_SPECIFICITY_FAILURE",
            "VALID_INCONCLUSIVE",
            "VALID_NEGATIVE_FROZEN_READER",
            "VALID_PRIOR_OVERRIDE_ONLY_PARENT_CORE_UNVERIFIED",
            "QUALIFIED_STAGE1B_REPLAY_V2",
        ),
        "terminal-state identity or priority changed",
    )
    _require(
        config["decision"].get("poor_reader_performance_stops_registered_arms") is False,
        "poor model performance cannot truncate registered arms",
    )
    _require(
        config["handoff"].get("only_return_file") == "STAGE_01B_REPLAY_V2_SERVER_RETURN.zh.md",
        "return filename changed",
    )


def load_config(path: str | Path | None = None, *, require_formal: bool = True) -> dict[str, Any]:
    source = canonical_config_path() if path is None else Path(path)
    value = read_json(source)
    if not isinstance(value, dict):
        raise ContractError("experiment config must be a JSON object")
    _validate(value)
    if require_formal:
        if FORMAL_CONFIG_FILE_SHA256 == "TO_BE_FROZEN":
            raise ContractError("formal config file identity was not frozen")
        observed = file_sha256(source)
        if observed != FORMAL_CONFIG_FILE_SHA256:
            raise ContractError(
                f"formal config file changed: expected {FORMAL_CONFIG_FILE_SHA256}, got {observed}"
            )
    return value


def scientific_config_sha256(config: Mapping[str, Any] | None = None) -> str:
    value = load_config() if config is None else config
    _validate(value)
    return value_sha256(value)


def scientific_implementation_files() -> tuple[Path, ...]:
    root = experiment_root()
    source = root / "src" / "switchdoor_stage1b_prior_override"
    return (
        root / "config" / "experiment.json",
        root / "EXPERIMENT_PROTOCOL.zh.md",
        *tuple(sorted(source.glob("*.py"))),
    )


def scientific_implementation_sha256() -> str:
    root = experiment_root()
    records = []
    for path in scientific_implementation_files():
        if not path.is_file():
            raise ContractError(f"missing scientific implementation file: {path}")
        records.append(
            {
                "path": str(path.relative_to(root)),
                "sha256": file_sha256(path),
            }
        )
    return value_sha256(records)


__all__ = [
    "FORMAL_CONFIG_FILE_SHA256",
    "MODEL_SEEDS",
    "PANEL",
    "PREFIXES",
    "PRIORS",
    "PROTOCOL_ID",
    "SCHEMA_VERSION",
    "SPLITS",
    "TARGETS",
    "ContractError",
    "canonical_config_path",
    "condition_id",
    "condition_role",
    "experiment_root",
    "factor_cells",
    "file_sha256",
    "load_config",
    "natural_condition_weight",
    "parse_utc",
    "probability_pair",
    "read_json",
    "replay_arms",
    "scientific_config_sha256",
    "scientific_implementation_sha256",
    "split_root_count",
    "split_roots_per_cell",
    "stable_domain_seed",
    "utc_now",
    "value_sha256",
    "write_json",
]
