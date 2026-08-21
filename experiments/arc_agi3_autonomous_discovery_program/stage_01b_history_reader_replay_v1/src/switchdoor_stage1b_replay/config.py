from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROTOCOL_ID = "arc-agi3-stage01b-history-reader-replay-v1"
SCHEMA_VERSION = "1.0"
PANELS = ("core_uniform", "prior_conditioned_goal_ordering")
SPLITS = ("train", "selection", "confirmation")
TARGETS = ("green", "blue")
PREFIXES = ("p2_causal_cut", "p3_l2_start_full")
MODEL_SEEDS = (2026081431, 2026081432, 2026081433, 2026081434, 2026081435)
FORMAL_CONFIG_SHA256 = "bf3b9f2e3264999cd5aab0c25d1fc347e79ac4e03d3e66f936041264d3f44624"


class ContractError(RuntimeError):
    """Raised when an artifact cannot support the registered scientific claim."""


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def canonical_config_path() -> Path:
    return experiment_root() / "config" / "experiment.json"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def parse_utc(value: object, *, name: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{name} must be a non-empty UTC timestamp")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ContractError(f"{name} is not an ISO timestamp") from error
    if result.tzinfo is None:
        raise ContractError(f"{name} must include a timezone")
    return result.astimezone(UTC)


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def value_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def stable_domain_seed(seed: int, *parts: object) -> int:
    payload = canonical_json_bytes([int(seed), *parts])
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, value: object) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def _require_mapping(value: object, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{name} must be an object")
    return value


def _require_exact_keys(value: Mapping[str, Any], expected: Sequence[str], *, name: str) -> None:
    if set(value) != set(expected):
        raise ContractError(f"{name} keys differ: {sorted(set(value) ^ set(expected))}")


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
    return int(config["design"]["splits"][split]["independent_root_dyad_count_per_panel"])


def split_roots_per_cell(config: Mapping[str, Any], split: str) -> int:
    if split not in SPLITS:
        raise ContractError(f"unregistered split: {split}")
    return int(config["design"]["splits"][split]["independent_root_dyads_per_factor_cell"])


def panel_priors(config: Mapping[str, Any], panel: str) -> tuple[float, ...]:
    if panel not in PANELS:
        raise ContractError(f"unregistered panel: {panel}")
    return tuple(float(value) for value in config["design"]["panels"][panel]["priors_p_green"])


def model_seeds(config: Mapping[str, Any]) -> tuple[int, ...]:
    return tuple(int(value) for value in config["upstream"]["v3_3_reader_bundle"]["seeds"])


def replay_arms(config: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(str(value) for value in config["replay"]["arms"])


def _validate(config: Mapping[str, Any]) -> None:
    if config.get("protocol_id") != PROTOCOL_ID or config.get("schema_version") != SCHEMA_VERSION:
        raise ContractError("protocol or schema identity changed")
    _require_exact_keys(
        _require_mapping(config.get("design", {}).get("panels"), name="design.panels"),
        PANELS,
        name="design.panels",
    )
    _require_exact_keys(
        _require_mapping(config.get("design", {}).get("splits"), name="design.splits"),
        SPLITS,
        name="design.splits",
    )
    expected_priors = {"core_uniform": (0.5,), "prior_conditioned_goal_ordering": (0.1, 0.9)}
    for panel, expected in expected_priors.items():
        if panel_priors(config, panel) != expected:
            raise ContractError(f"registered priors changed for {panel}")
    if tuple(config["design"]["target_twins"]) != TARGETS:
        raise ContractError("target twins changed")
    if len(factor_cells(config)) != 36 or len(set(factor_cells(config))) != 36:
        raise ContractError("the registered design must contain exactly 36 unique factor cells")
    expected_splits = {
        "train": (2304, 64, 2026082111),
        "selection": (576, 16, 2026082112),
        "confirmation": (2304, 64, 2026082113),
    }
    for split, expected in expected_splits.items():
        value = config["design"]["splits"][split]
        observed = (
            int(value["independent_root_dyad_count_per_panel"]),
            int(value["independent_root_dyads_per_factor_cell"]),
            int(value["generation_seed"]),
        )
        if observed != expected or observed[0] != observed[1] * 36:
            raise ContractError(f"registered split design changed for {split}")
    if model_seeds(config) != MODEL_SEEDS:
        raise ContractError("the five seed-matched upstream readers changed")
    if config["upstream"]["stage1a"]["collection_arm"] != "active_goal_main":
        raise ContractError("Stage 1A collection arm changed")
    if config["history"]["formal_main_prefix"] != "p3_l2_start_full" or config["history"][
        "causal_support_prefix"
    ] != "p2_causal_cut":
        raise ContractError("registered prefix boundary changed")
    if config["history"]["reader_branch_events_write_back_to_history"] is not False:
        raise ContractError("replay branch must never write back into reader history")
    if int(config["replay"]["reader_calls_per_branch"]) != 1:
        raise ContractError("the reader must be called exactly once per replay branch")
    required_arms = {
        "exact_belief_replay",
        "structured_history_oracle",
        "reader_adapted_main",
        "reader_zero_shot",
        "reader_scratch",
        "level_reset_prior_only",
        "last_factual_win_t7",
        "key_event_direction_masked",
        "postfeedback_tail_masked",
        "opposite_twin_history",
        "same_target_donor",
        "history_shuffle",
        "reader_computed_but_blocked",
    }
    if set(replay_arms(config)) != required_arms or len(replay_arms(config)) != len(required_arms):
        raise ContractError("replay arm registry changed")
    training = config["training"]
    if (
        int(training["epochs"]) != 20
        or int(training["batch_size"]) != 128
        or float(training["learning_rate"]) != 0.0003
        or float(training["weight_decay"]) != 0.0001
        or float(training["gradient_clip"]) != 1.0
        or training["early_stopping"] is not False
        or training["choose_best_seed_epoch_or_checkpoint"] is not False
    ):
        raise ContractError("registered HistoryGRU training recipe changed")
    temperatures = tuple(float(value) for value in training["calibration"]["temperature_grid"])
    if temperatures != (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0):
        raise ContractError("registered calibration grid changed")
    bootstrap = config["statistics"]["bootstrap"]
    if (
        int(bootstrap["replicates"]) != 20000
        or int(bootstrap["seed"]) != 2026082191
        or float(bootstrap["confidence_level"]) != 0.95
        or bootstrap["unit"] != "complete root dyad"
    ):
        raise ContractError("registered root bootstrap changed")
    decision = config["decision"]
    expected_decision = {
        "fresh_win_t7_accuracy_min": 0.95,
        "fresh_win_t7_ci_lower_min": 0.9,
        "structured_oracle_exact_match_min": 1.0,
        "exact_replay_match_min": 1.0,
        "minimum_exact_minus_level_reset_l2_efficiency": 0.02,
        "exact_level_reset_ci_lower_must_exceed": 0.0,
        "minimum_exact_flipped_first_intent_disagreement": 0.95,
    }
    if {key: float(decision["assay"][key]) for key in expected_decision} != expected_decision:
        raise ContractError("registered assay thresholds changed")
    expected_reader = {
        "primary_point_min": -0.01,
        "primary_ci_lower_min": -0.02,
        "first_intent_agreement_point_min": 0.95,
        "first_intent_agreement_ci_lower_min": 0.9,
        "reader_minus_level_reset_point_min": 0.02,
        "reader_minus_level_reset_ci_lower_must_exceed": 0.0,
        "p2_first_intent_agreement_point_min": 0.95,
        "p2_first_intent_agreement_ci_lower_min": 0.9,
        "tail_masked_first_intent_agreement_point_min": 0.95,
        "tail_masked_first_intent_agreement_ci_lower_min": 0.9,
        "opposite_history_route_flip_point_min": 0.95,
        "opposite_history_route_flip_ci_lower_min": 0.9,
        "all_five_loso_primary_points_must_meet": -0.02,
    }
    if {key: float(decision["reader"][key]) for key in expected_reader} != expected_reader:
        raise ContractError("registered reader thresholds changed")
    if config["decision"]["poor_performance_stops_registered_arms"] is not False:
        raise ContractError("poor performance cannot stop registered arms")
    if config["handoff"]["only_return_file"] != "STAGE_01B_REPLAY_SERVER_RETURN.zh.md":
        raise ContractError("single return filename changed")


def load_config(path: str | Path | None = None, *, require_formal: bool = True) -> dict[str, Any]:
    source = canonical_config_path() if path is None else Path(path)
    value = read_json(source)
    if not isinstance(value, dict):
        raise ContractError("experiment config must be a JSON object")
    _validate(value)
    if require_formal and FORMAL_CONFIG_SHA256 != "TO_BE_FROZEN":
        observed = file_sha256(source)
        if observed != FORMAL_CONFIG_SHA256:
            raise ContractError(
                f"formal config digest changed: expected {FORMAL_CONFIG_SHA256}, got {observed}"
            )
    return value


def scientific_config_sha256(config: Mapping[str, Any] | None = None) -> str:
    value = load_config() if config is None else config
    _validate(value)
    return value_sha256(value)


def scientific_implementation_files() -> tuple[Path, ...]:
    root = experiment_root()
    source = root / "src" / "switchdoor_stage1b_replay"
    return (
        root / "config" / "experiment.json",
        root / "EXPERIMENT_PROTOCOL.zh.md",
        *tuple(sorted(source.glob("*.py"))),
    )


def scientific_implementation_sha256() -> str:
    digest = hashlib.sha256()
    root = experiment_root()
    for path in scientific_implementation_files():
        if not path.is_file():
            raise ContractError(f"missing scientific implementation file: {path}")
        try:
            label = str(path.relative_to(root))
        except ValueError:
            label = path.name
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(file_sha256(path)))
        digest.update(b"\0")
    return digest.hexdigest()


def probability_pair(value: Sequence[float], *, name: str = "belief") -> tuple[float, float]:
    if len(value) != 2:
        raise ContractError(f"{name} must contain two probabilities")
    result = float(value[0]), float(value[1])
    if any(not math.isfinite(item) or item < 0.0 for item in result) or not math.isclose(
        sum(result), 1.0, abs_tol=1e-7, rel_tol=0.0
    ):
        raise ContractError(f"{name} must be finite, non-negative and sum to one")
    return result
