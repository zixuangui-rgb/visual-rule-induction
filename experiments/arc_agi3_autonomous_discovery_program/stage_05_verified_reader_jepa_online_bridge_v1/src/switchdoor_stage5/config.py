"""Strict loader for the sole Stage 5 scientific fact source."""

from __future__ import annotations

import json
import sysconfig
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .contracts import ContractError, canonical_sha256, reject_duplicate_json_keys

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
SOURCE_CONFIG = PACKAGE_ROOT / "config" / "experiment.json"
INSTALLED_CONFIG = (
    Path(sysconfig.get_path("data")) / "share" / "switchdoor-stage5" / "config" / "experiment.json"
)
DEFAULT_CONFIG_PATH = SOURCE_CONFIG if SOURCE_CONFIG.is_file() else INSTALLED_CONFIG

PROTOCOL_ID = "switchdoor-stage5-verified-reader-jepa-online-bridge-v1"
REGISTERED_CONFIG_SHA256 = "4aec82f420c8772b475b71477576c8d05b2930760322f69b6182c94935cc07d5"
ARMS = (
    "oracle_rule_from_start_jepa",
    "exact_online_event_jepa",
    "qwen_online_verified_jepa",
    "reader_output_blocked_blind_jepa",
)
MAPPINGS = ("same_color", "cross_color")
RESULT_STATES = (
    "INVALID_EXECUTION_CONTRACT",
    "INDETERMINATE_NO_STRUCTURAL_HEADROOM",
    "JEPA_CONTEXT_BRIDGE_FAILED",
    "VALID_NO_READER_GAIN",
    "VALID_INCONCLUSIVE",
    "UNSTABLE_READER_JEPA_BRIDGE",
    "QUALIFIED_VERIFIED_READER_JEPA_ONLINE_BRIDGE",
)


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be an object")
    return value


def _sequence(value: Any, label: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractError(f"{label} must be an array")
    return value


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    if value.get("schema_version") != 1 or value.get("protocol_id") != PROTOCOL_ID:
        raise ContractError("Stage 5 schema or protocol identity changed")
    if value.get("protocol_status") != "FROZEN_DESIGN_NO_FORMAL_RESULT":
        raise ContractError("source config must not claim a formal result")
    if value.get("machine_fact_source") != "config/experiment.json":
        raise ContractError("experiment.json must remain the sole machine fact source")

    design = _mapping(value.get("design"), "design")
    if (
        design.get("trained_modules") != []
        or design.get("formal_panel") != "delayed_distractor"
        or design.get("interface_only_panel") != "decisive_bridge"
        or design.get("interface_panel_promotion_eligible") is not False
        or design.get("prediction_can_update_factual_ledger_or_belief") is not False
        or design.get("probe_selection_uses_jepa") is not False
        or design.get("recursive_latent_rollout") is not False
        or design.get("performance_based_early_stop") is not False
    ):
        raise ContractError("Stage 5 isolation boundary changed")

    reader = _mapping(value.get("reader"), "reader")
    if (
        reader.get("base_model_id") != "Qwen/Qwen3.5-9B"
        or reader.get("adapter_seeds") != [0, 1, 2]
        or reader.get("temperature") != 0
        or reader.get("max_new_tokens") != 128
        or reader.get("max_input_tokens") != 1024
        or reader.get("wall_clock_timeout_seconds") != 120
        or reader.get("semantic_retries") != 0
        or reader.get("query_points")
        != ["pre_evidence", "post_informative_interact", "bridge_post"]
        or reader.get("qwen_and_blocked_share_raw_receipt_bytes") is not True
    ):
        raise ContractError("Reader model or query budget changed")

    jepa = _mapping(value.get("jepa"), "jepa")
    if (
        jepa.get("source_protocol_id") != "switchdoor-stage4b-stable-rule-action-jepa-selection-v1"
        or jepa.get("required_source_result_state") != "QUALIFIED_STABLE_RULE_JEPA_PIPELINE"
        or jepa.get("encoder_frozen") is not True
        or jepa.get("encoder_output_shape") != [49, 768]
        or jepa.get("selected_predictor_id") != "P0_stage4_broadcast_weighted_mse"
        or jepa.get("selected_predictor_optimizer") != "registered"
        or jepa.get("selected_predictor_checkpoint_epoch") != 40
        or jepa.get("selected_predictor_weight_mode") != "raw"
        or jepa.get("selected_readout_id") != "V2_five_action_listwise_ce"
        or jepa.get("selected_readout_checkpoint_epoch") != 40
        or jepa.get("selected_readout_weight_mode") != "raw"
        or jepa.get("optimizer_updates") != 0
    ):
        raise ContractError("frozen Stage 4B selection changed")
    stacks = tuple(_sequence(jepa.get("stacks"), "jepa.stacks"))
    if len(stacks) != 6 or any(not isinstance(stack, Mapping) for stack in stacks):
        raise ContractError("Stage 5 requires six frozen JEPA stacks")
    stack_ids = [str(stack.get("stack_id")) for stack in stacks]
    if len(set(stack_ids)) != 6:
        raise ContractError("JEPA stack identities must be unique")
    observed_pairs = {
        (int(stack["reader_seed"]), int(stack["order_seed"]))
        for stack in stacks  # type: ignore[index]
    }
    if observed_pairs != {(seed, order) for seed in range(3) for order in (2026082991, 2026082992)}:
        raise ContractError("Reader/order stack crossing changed")

    arms = tuple(_sequence(value.get("arms"), "arms"))
    if tuple(row.get("arm_id") for row in arms if isinstance(row, Mapping)) != ARMS:
        raise ContractError("formal arm roster or order changed")

    history = _mapping(value.get("history"), "history")
    templates = tuple(_sequence(history.get("templates"), "history.templates"))
    action_names = {"MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT"}
    if (
        history.get("delayed_template_count") != 16
        or len(templates) != 16
        or [row.get("template_id") for row in templates if isinstance(row, Mapping)]
        != [f"delayed_{index:02d}" for index in range(16)]
        or any(
            not isinstance(row, Mapping)
            or set(row) != {"template_id", "distractor_actions"}
            or not isinstance(row.get("distractor_actions"), list)
            or not row["distractor_actions"]
            or any(action not in action_names for action in row["distractor_actions"])
            for row in templates
        )
        or history.get("shared_route_to_red_switch") != ["MOVE_RIGHT", "MOVE_RIGHT"]
        or history.get("bridge_template")
        != {"template_id": "bridge_shortest", "distractor_actions": []}
    ):
        raise ContractError("real acquisition history registry changed")

    population = _mapping(value.get("population"), "population")
    formal = _mapping(population.get("formal"), "population.formal")
    bridge = _mapping(population.get("bridge"), "population.bridge")
    if (
        population.get("independent_unit") != "canonical_l3_topology_orbit"
        or formal.get("root_count") != 64
        or formal.get("level_id") != "L3"
        or formal.get("mapping_twins") != list(MAPPINGS)
        or formal.get("decision_cells_per_root") != 1
        or formal.get("d4_transform_count") != 8
        or formal.get("roots_per_d4_transform") != 8
        or formal.get("history_template_count") != 16
        or formal.get("roots_per_history_template") != 4
        or formal.get("learned_score_based_root_selection") is not False
    ):
        raise ContractError("formal population or independent unit changed")
    if (
        bridge.get("new_l3_root_count") != 1
        or bridge.get("visual_transform") != "identity"
        or bridge.get("switch_context") != "red_switch_closed"
        or bridge.get("jepa_order_seed") != 2026082991
        or bridge.get("mappings") != 2
        or bridge.get("reader_seeds") != 3
        or bridge.get("census_cells") != 6
        or bridge.get("reader_calls") != 6
        or bridge.get("decision_rows") != 24
        or bridge.get("sampling_interval") is not None
        or bridge.get("promotion_eligible") is not False
    ):
        raise ContractError("bridge interface census changed")

    fixed = _mapping(value.get("fixed_denominator"), "fixed_denominator")
    expected_rows = int(formal["root_count"]) * len(MAPPINGS) * len(ARMS) * len(stacks)
    expected_acquisitions = int(formal["root_count"]) * len(MAPPINGS) * 3
    if (
        fixed.get("formal_roots") != 64
        or fixed.get("formal_decision_rows") != expected_rows
        or fixed.get("formal_acquisition_rows") != expected_acquisitions
        or fixed.get("formal_unique_reader_calls") != expected_acquisitions * 2
        or fixed.get("bridge_census_cells") != 6
        or fixed.get("bridge_decision_rows") != 24
        or fixed.get("include_reader_unknown_rejected_format_error_timeout") is not True
        or fixed.get("include_predictor_readout_invalid_or_no_action") is not True
    ):
        raise ContractError("fixed denominator arithmetic changed")

    analysis = _mapping(value.get("analysis"), "analysis")
    bootstrap = _mapping(analysis.get("bootstrap"), "analysis.bootstrap")
    replay = _mapping(analysis.get("independent_jepa_replay"), "analysis.independent_jepa_replay")
    if (
        analysis.get("primary_metric") != "post_feedback_penalized_primitive_action_cost"
        or analysis.get("failure_penalty_multiplier") != 3
        or analysis.get("primary_contrast")
        != "reader_output_blocked_blind_jepa_minus_qwen_online_verified_jepa"
        or analysis.get("beneficial_direction") != "greater_than_zero"
        or analysis.get("performance_rule_is_not_a_run_stopping_gate") is not True
        or replay.get("scientific_gate") != "action_route_rule_status_cost_exact"
        or replay.get("finite_action_score_drift") != "diagnostic_only_no_tolerance_gate"
        or replay.get("predicted_successor_hash_drift") != "diagnostic_only_no_tolerance_gate"
        or bootstrap.get("draws") != 10000
        or bootstrap.get("confidence_level") != 0.95
        or bootstrap.get("seed") != 2026083006
    ):
        raise ContractError("primary analysis changed")
    if tuple(_sequence(value.get("result_states"), "result_states")) != RESULT_STATES:
        raise ContractError("result-state vocabulary changed")
    if canonical_sha256(dict(value)) != REGISTERED_CONFIG_SHA256:
        raise ContractError("registered Stage 5 scientific config bytes changed")
    return dict(value)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = DEFAULT_CONFIG_PATH if path is None else Path(path)
    try:
        value = json.loads(
            source.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_json_keys
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot load Stage 5 config: {source}") from exc
    if not isinstance(value, Mapping):
        raise ContractError("Stage 5 config must be one JSON object")
    return validate_config(value)


def scientific_config_sha256(path: str | Path | None = None) -> str:
    return canonical_sha256(load_config(path))


__all__ = [
    "ARMS",
    "DEFAULT_CONFIG_PATH",
    "MAPPINGS",
    "PROTOCOL_ID",
    "REGISTERED_CONFIG_SHA256",
    "RESULT_STATES",
    "load_config",
    "scientific_config_sha256",
    "validate_config",
]
