from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PROTOCOL_ID = "arc-agi3-stage01-active-goal-discovery-v1"
PANELS = ("core_uniform", "prior_conditioned_goal_ordering")
SPLITS = ("development", "selection", "confirmation")
ACTIONS = ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
TARGETS = ("green", "blue")
REGISTERED_CONFIG_SHA256 = "842a190481c776d4a485323df31ae35222ce0eb99a68c02e1b5365e1556bf890"
REQUIRED_ARMS = (
    "oracle_target",
    "scripted_v33",
    "random_legal_cycle_safe",
    "nearest_first",
    "progress_only",
    "novelty_only",
    "active_goal_main",
)


class ContractError(ValueError):
    """The scientific contract, registered identity, or evidence grid is invalid."""


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return experiment_root() / "config" / "experiment.json"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(token: str) -> Any:
    raise ContractError(f"non-finite JSON constant: {token}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def scientific_config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scientific_implementation_sha256(
    config: Mapping[str, Any],
    *,
    root: str | Path | None = None,
) -> str:
    """Hash the scientific implementation that must stay frozen after selection.

    The digest intentionally covers the canonical config value, the human protocol,
    and every Python source file in the reference package.  It excludes paths,
    caches, logs, generated data, and server environment metadata so engineering
    adaptations remain possible before selection without making runtime layout a
    scientific condition.
    """

    package_root = experiment_root() if root is None else Path(root)
    protocol_path = package_root / "EXPERIMENT_PROTOCOL.zh.md"
    source_root = package_root / "src" / "switchdoor_stage1a"
    if not protocol_path.is_file() or not source_root.is_dir():
        raise ContractError("scientific implementation files are incomplete")
    records = [
        {
            "path": "config/experiment.json#canonical",
            "sha256": scientific_config_sha256(config),
        },
        {
            "path": "EXPERIMENT_PROTOCOL.zh.md",
            "sha256": file_sha256(protocol_path),
        },
    ]
    records.extend(
        {
            "path": str(path.relative_to(package_root)),
            "sha256": file_sha256(path),
        }
        for path in sorted(source_root.glob("*.py"))
    )
    if len(records) <= 2:
        raise ContractError("scientific implementation source set is empty")
    payload = json.dumps(
        records,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stable_domain_seed(seed: int, *parts: object) -> int:
    payload = "\x1f".join((str(seed), *(str(part) for part in parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def factor_cells(config: Mapping[str, Any]) -> tuple[tuple[str, str, str], ...]:
    factors = config["design"]["factors"]
    return tuple(
        (topology, cost, button)
        for topology in factors["topology"]
        for cost in factors["probe_cost_direction"]
        for button in factors["button_position"]
    )


def panel_arms(config: Mapping[str, Any], panel: str) -> tuple[str, ...]:
    if panel not in PANELS:
        raise ContractError(f"unregistered panel: {panel}")
    return tuple(config["policies"]["panel_arms"][panel])


def split_root_count(config: Mapping[str, Any], split: str) -> int:
    if split not in SPLITS:
        raise ContractError(f"unregistered split: {split}")
    return int(config["design"]["splits"][split]["independent_root_dyad_count_per_panel"])


def _validate(config: Mapping[str, Any]) -> None:
    _require(config.get("protocol_id") == PROTOCOL_ID, "protocol identity changed")
    _require(config.get("schema_version") == "1.0", "unsupported schema version")

    task = config.get("task", {})
    _require(task.get("grid_size") == 7, "Stage 1A uses a 7x7 grid")
    _require(tuple(task.get("actions", ())) == ACTIONS, "primitive action set changed")
    _require(tuple(task.get("target_colors", ())) == TARGETS, "target order changed")
    _require(task.get("levels_per_root") == 2, "each root must contain L1 and L2")
    _require(task.get("fixed_target_across_levels") is True, "target must persist into L2")
    _require(task.get("one_real_action_then_replan") is True, "runner must replan each step")

    design = config.get("design", {})
    _require(tuple(design.get("panels", {})) == PANELS, "panel order or identity changed")
    _require(design.get("panels_use_independent_root_banks") is True, "panels need fresh banks")
    _require(design.get("root_id_and_dyad_id_are_identical") is True, "ambiguous unit identity")
    priors = {
        name: tuple(float(value) for value in design["panels"][name]["priors_p_green"])
        for name in PANELS
    }
    _require(priors["core_uniform"] == (0.5,), "Core prior must be uniform")
    _require(
        priors["prior_conditioned_goal_ordering"] == (0.1, 0.9),
        "goal-ordering priors changed",
    )
    _require(tuple(design.get("splits", {})) == SPLITS, "split order or identity changed")
    cells = factor_cells(config)
    _require(len(cells) == 36 and len(set(cells)) == 36, "factor grid must contain 36 cells")
    expected_factors = {
        "topology": ("straight_h", "straight_v", "zigzag_h", "zigzag_v"),
        "probe_cost_direction": ("green_cheaper", "blue_cheaper", "symmetric"),
        "button_position": ("near_start", "off_axis", "near_door"),
    }
    for factor, expected in expected_factors.items():
        _require(
            tuple(design["factors"].get(factor, ())) == expected,
            f"registered {factor} factor identities changed",
        )
    _require(
        design["factors"].get("exact_balance_within_panel_and_split") is True,
        "factor balance requirement changed",
    )
    _require(
        design["factors"].get("d4_equivalent_layouts_cannot_cross_splits") is True,
        "D4 split isolation requirement changed",
    )
    expected_splits = {
        "development": (2304, 64, 2026082011),
        "selection": (576, 16, 2026082012),
        "confirmation": (2304, 64, 2026082013),
    }
    split_seeds: set[int] = set()
    for split in SPLITS:
        entry = design["splits"][split]
        count = int(entry["independent_root_dyad_count_per_panel"])
        seed = int(entry["generation_seed"])
        _require(count > 0 and count % len(cells) == 0, f"{split} roots must balance 36 cells")
        _require(seed not in split_seeds, "generation seeds must be unique")
        split_seeds.add(seed)
        per_cell = int(design["independent_root_dyads_per_factor_cell"][split])
        _require(per_cell * len(cells) == count, f"{split} per-cell dyad count does not close")
        _require(
            (count, per_cell, seed) == expected_splits[split],
            f"registered {split} size, cell count, or generation seed changed",
        )
    _require(tuple(design.get("target_twins", ())) == TARGETS, "target twins changed")
    layout = design.get("layout", {})
    action_range = layout.get("oracle_action_range_per_level")
    _require(
        isinstance(action_range, list)
        and len(action_range) == 2
        and 0 < int(action_range[0]) <= int(action_range[1]),
        "invalid oracle action range",
    )
    _require(layout.get("eligibility_uses_target_or_student_results") is False, "biased filter")
    _require(
        layout.get("require_context_independent_reversal_feasible_band") is True,
        "reversal-feasible layout eligibility changed",
    )
    _require(
        float(layout.get("minimum_unique_teacher_expected_cost_gap", 0.0)) == 2.0,
        "minimum teacher expected-cost gap changed",
    )
    _require(tuple(int(value) for value in action_range) == (8, 24), "oracle action range changed")
    _require(int(layout.get("maximum_extra_walls", -1)) == 3, "maximum extra walls changed")

    policies = config.get("policies", {})
    _require(
        tuple(policies.get("required_stage1_arms", ())) == REQUIRED_ARMS,
        "required seven-arm panel changed",
    )
    expected_panel_arms = {
        "core_uniform": (
            *REQUIRED_ARMS,
            "bayes_goal_teacher",
            "no_feedback_update",
            "level_reset",
        ),
        "prior_conditioned_goal_ordering": (
            *REQUIRED_ARMS,
            "bayes_goal_teacher",
            "no_feedback_update",
            "level_reset",
            "prior_blind",
        ),
    }
    for panel in PANELS:
        arms = panel_arms(config, panel)
        _require(len(arms) == len(set(arms)), f"duplicate arm in {panel}")
        _require(arms == expected_panel_arms[panel], f"registered arm grid changed in {panel}")
    _require(
        {"bayes_goal_teacher", "no_feedback_update", "level_reset"}.issubset(
            panel_arms(config, "core_uniform")
        ),
        "Core omits a registered causal control",
    )
    _require(
        {
            "bayes_goal_teacher",
            "no_feedback_update",
            "level_reset",
            "prior_blind",
        }.issubset(panel_arms(config, "prior_conditioned_goal_ordering")),
        "goal-ordering panel omits a registered causal control",
    )
    _require(
        tuple(policies.get("scripted_probe_orders", ())) == ("green_first", "blue_first"),
        "scripted orders changed",
    )
    _require(int(policies.get("random_repetitions", 0)) == 8, "random repetitions changed")
    _require(int(policies.get("deterministic_repetitions", 0)) == 1, "deterministic repeats")
    _require(
        tuple(policies.get("common_candidate_intents", ())) == TARGETS,
        "candidate intent order changed",
    )

    budget = config.get("budget", {})
    _require(int(budget.get("action_cap_multiplier", 0)) == 3, "action cap multiplier changed")
    _require(
        budget.get("same_cap_for_all_levels_arms_twins_priors_and_repeats_within_root") is True,
        "root cap must be shared",
    )
    _require(int(budget.get("planner_candidate_budget", 0)) == 2, "two intents are required")

    randomization = config.get("randomization", {})
    _require(randomization.get("domain_separated") is True, "RNG domains must stay separated")
    expected_randomization = {
        "panel_seed": 2026082041,
        "target_seed": 2026082042,
        "prior_seed": 2026082043,
        "arm_order_seed": 2026082051,
        "random_policy_seed": 2026082061,
    }
    _require(
        all(
            int(randomization.get(key, -1)) == value
            for key, value in expected_randomization.items()
        ),
        "registered randomization seeds changed",
    )
    _require(
        tuple(randomization.get("tie_break_order", ())) == TARGETS,
        "registered tie-break order changed",
    )

    statistics = config.get("statistics", {})
    _require(
        statistics.get("primary_metric") == "completion_weighted_oracle_normalized_efficiency",
        "primary metric changed",
    )
    bootstrap = statistics.get("bootstrap", {})
    _require(bootstrap.get("unit") == "complete_root_dyad", "bootstrap unit is not root")
    _require(int(bootstrap.get("replicates", 0)) == 20000, "bootstrap repetitions changed")
    _require(int(bootstrap.get("seed", -1)) == 2026082091, "bootstrap seed changed")
    _require(float(bootstrap.get("confidence_level", 0.0)) == 0.95, "confidence changed")
    _require(
        tuple(bootstrap.get("stratified_by", ()))
        == ("topology", "probe_cost_direction", "button_position"),
        "bootstrap strata changed",
    )
    candidates = tuple(statistics.get("selection_baseline_candidates", ()))
    expected_candidates = (
        "scripted_v33",
        "random_legal_cycle_safe",
        "nearest_first",
        "progress_only",
        "novelty_only",
    )
    _require(candidates == expected_candidates, "selection baseline candidates changed")
    _require(
        tuple(statistics.get("selection_tie_order", ()))
        == (
            "progress_only",
            "nearest_first",
            "scripted_v33",
            "random_legal_cycle_safe",
            "novelty_only",
        ),
        "selection tie order changed",
    )

    decision = config.get("decision", {})
    _require(
        decision.get("poor_performance_stops_registered_arms") is False,
        "poor performance cannot stop the panel",
    )
    core = decision["core_uniform"]
    expected_core = {
        "noninferiority_margin": 0.01,
        "active_teacher_optimal_intent_agreement_min": 1.0,
        "minimum_active_minus_level_reset_l2_cost_efficiency": 0.02,
        "l2_directional_correctness_min": 0.95,
    }
    _require(
        all(float(core.get(key, -1.0)) == value for key, value in expected_core.items()),
        "Core decision thresholds changed",
    )
    ordering = decision["prior_conditioned_goal_ordering"]
    expected_ordering = {
        "minimum_primary_effect": 0.02,
        "primary_ci_lower_must_exceed": 0.0,
        "minimum_teacher_progress_decision_disagreement_fraction": 0.25,
        "prior_flip_teacher_agreement_min": 0.95,
        "active_teacher_optimal_intent_agreement_min": 1.0,
        "active_teacher_noninferiority_margin": 0.01,
    }
    _require(
        all(float(ordering.get(key, -1.0)) == value for key, value in expected_ordering.items()),
        "goal-ordering decision thresholds changed",
    )
    _require(
        tuple(decision.get("states", ()))
        == (
            "CONTRACT_INVALID",
            "ASSAY_INDETERMINATE",
            "VALID_NEGATIVE",
            "VALID_INCONCLUSIVE",
            "QUALIFIED_LOW_REGRET_CLOSED_LOOP",
            "QUALIFIED_PRIOR_CONDITIONED_GOAL_ORDERING",
        ),
        "registered decision states changed",
    )

    handoff = config.get("handoff", {})
    _require(
        handoff.get("only_return_file") == "STAGE_01_SERVER_RETURN.zh.md",
        "single return document identity changed",
    )
    _require(handoff.get("server_keeps_raw_artifacts") is True, "raw evidence must remain")
    _require(
        handoff.get("markdown_must_include_machine_readable_json_appendix") is True,
        "single Markdown must retain its machine-readable appendix",
    )
    _require(
        scientific_config_sha256(config) == REGISTERED_CONFIG_SHA256,
        "canonical registered config changed; create a new protocol version instead",
    )


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = default_config_path() if path is None else Path(path)
    with source.open("r", encoding="utf-8") as handle:
        value = json.load(
            handle,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    if not isinstance(value, dict):
        raise ContractError("scientific config must be a JSON object")
    _validate(value)
    return value


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
