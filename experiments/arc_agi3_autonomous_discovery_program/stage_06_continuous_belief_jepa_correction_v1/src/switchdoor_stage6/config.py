"""Load and validate the single Stage 6 scientific source of truth."""

from __future__ import annotations

import json
import sysconfig
from functools import lru_cache
from pathlib import Path
from typing import Any

from .contracts import ContractError, canonical_sha256, reject_duplicate_json_keys


def _config_path() -> Path:
    source = Path(__file__).resolve().parents[2] / "config" / "experiment.json"
    if source.is_file():
        return source
    return (
        Path(sysconfig.get_path("data"))
        / "share"
        / "switchdoor-stage6"
        / "config"
        / "experiment.json"
    )


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    try:
        value = json.loads(
            _config_path().read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError("cannot load Stage 6 scientific config") from exc
    if not isinstance(value, dict):
        raise ContractError("Stage 6 config must be an object")
    population = value.get("population")
    design = value.get("design")
    action_cap = design.get("action_cap") if isinstance(design, dict) else None
    belief = value.get("belief")
    reader = value.get("reader")
    statistics = value.get("statistics")
    qualification = value.get("qualification")
    if (
        value.get("schema") != "switchdoor-stage6-experiment-config-v1"
        or value.get("protocol_id") != "switchdoor-stage6-continuous-belief-jepa-correction-v1"
        or not isinstance(population, dict)
        or population.get("canonical_roots") != 64
        or population.get("blocks") != 384
        or population.get("trajectory_rows") != 1536
        or population.get("arms_per_block") != 4
        or len(population.get("selected_source_candidate_positions", [])) != 64
        or len(population.get("lineages", [])) != 3
        or not isinstance(design, dict)
        or design.get("arms")
        != [
            "online_multi_belief_jepa",
            "reader_update_blocked_multi_belief_jepa",
            "reactive_map_jepa",
            "oracle_singleton_jepa",
        ]
        or design.get("public_geometry_router_only_outside_registered_choice_states") is not True
        or design.get("registered_choice_state")
        != "diagnostic_probe_or_catalog_rule_first_action_disagreement"
        or design.get("jepa_deployment_scope")
        != "fresh_initial_corridor_and_post_door_rule_forks_beyond_stage4b_switch_position_qualification"
        or design.get("optimizer_updates") != 0
        or design.get("performance_based_early_stop") is not False
        or not isinstance(action_cap, dict)
        or action_cap.get("policy")
        != "per_level_three_times_private_oracle_shortest_length_then_sum_penalties"
        or not isinstance(belief, dict)
        or belief.get("strata") != {"uniform": 32, "skew": 32}
        or belief.get("reader_output_is_probability") is not False
        or not isinstance(reader, dict)
        or reader.get("query_policy") != "first_informative_real_interact_per_nonoracle_trajectory"
        or reader.get("evidence_window")
        != "up_to_three_trailing_same_level_events_ending_in_trigger"
        or reader.get("max_events_per_prompt") != 3
        or reader.get("max_calls_per_nonoracle_trajectory") != 1
        or reader.get("later_informative_events_do_not_requery") is not True
        or reader.get("full_factual_ledger_remains_separate_for_provenance") is not True
        or reader.get("max_input_tokens") != 1024
        or reader.get("strict_generate_parse_verify_calls") != 1
        or reader.get("semantic_retries") != 0
        or reader.get("query_after_real_interact_only") is not True
        or not isinstance(statistics, dict)
        or statistics.get("bootstrap_draws") != 10000
        or statistics.get("bootstrap_seed") != 2026083104
        or statistics.get("exact_bootstrap_seed") != 2026083105
        or statistics.get("no_pseudoreplication") is not True
        or not isinstance(qualification, dict)
        or qualification.get("result_state_precedence")
        != [
            "INVALID_EXECUTION_CONTRACT",
            "INDETERMINATE_NO_CONTINUOUS_HEADROOM",
            "ONLINE_BELIEF_UPDATE_FAILED",
            "JEPA_BELIEF_ACTION_COUPLING_FAILED",
            "VALID_NO_ONLINE_CORRECTION_GAIN",
            "VALID_INCONCLUSIVE",
            "UNSTABLE_CONTINUOUS_BELIEF_LOOP",
            "QUALIFIED_CONTINUOUS_BELIEF_JEPA_CORRECTION",
        ]
        or qualification.get("qualification_requires")
        != [
            "fixed_denominator_complete",
            "model_free_exact_challenge_headroom_ci_lower_gt_zero",
            "primary_ci_lower_gt_zero",
            "all_three_lineage_primary_directions_positive",
            "all_accepted_updates_grounded_in_real_events_and_correct",
            "all_wrong_skew_online_rows_recover_after_first_accepted_decisive_event",
            "each_lineage_has_post_update_conditioned_vs_blind_action_influence",
        ]
    ):
        raise ContractError("Stage 6 scientific config violates the frozen contract")
    return value


def scientific_config_sha256() -> str:
    return canonical_sha256(load_config())


__all__ = ["load_config", "scientific_config_sha256"]
