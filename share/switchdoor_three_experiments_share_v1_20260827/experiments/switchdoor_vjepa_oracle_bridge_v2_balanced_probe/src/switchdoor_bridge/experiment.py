"""Four-condition J0.5 experiment runner.

Scientific failures produced by the visual bridge are serialized as ordinary
rows and remain in the fixed denominator.  Infrastructure/model invocation
exceptions are intentionally not caught: a partial file is retained for
diagnosis, but it is never accepted as a completed result.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from switchdoor_oracle.agent import run_full_rule_oracle, run_state_only_oracle
from switchdoor_oracle.model import (
    RULES,
    Action as OracleAction,
    HiddenRuleEnvironment,
    Rule,
    WorldSpec,
    state_to_dict,
)
from switchdoor_oracle.scenarios import make_scenarios
from visual_rule_baseline.core import Action as LegacyAction
from visual_rule_baseline.renderer import DEFAULT_RENDERER_CONFIG

from .bridge import (
    MultiSeedObserver,
    ObservationRecord,
    PerceptionSession,
    VisualRunResult,
    run_visual_full_rule,
    run_visual_state_only,
)
from .freeze import verify_scientific_freeze
from .io_utils import read_json, sha256_file
from .layouts import (
    GRID_SIZE,
    MAX_ACTIONS,
    SEARCH_HORIZON,
    SPLIT_COUNTS,
    RootRecord,
    canonical_orbit_hash,
    read_roots_jsonl,
    world_spec_to_dict,
)
from .observer import (
    MODEL_INPUT_SIZE,
    NATIVE_PATCH_GRID,
    OUTPUT_CHANNELS,
    POOL_GRID,
    PROBE_SEEDS,
    VISUAL_CONDITION_ID,
    VJEPA_CHECKPOINT_KEY,
    VJEPA_CHECKPOINT_SHA256,
    VJEPA_MODEL_ID,
    VJEPA_SOURCE_COMMIT,
)


RAW_RESULT_SCHEMA_VERSION = 1
CONDITIONS = (
    "symbolic_full_rule",
    "symbolic_state_only",
    "visual_full_rule",
    "visual_state_only",
)
SYMBOLIC_CONDITIONS = frozenset(CONDITIONS[:2])
VISUAL_CONDITIONS = frozenset(CONDITIONS[2:])


@dataclass(frozen=True)
class StageRoot:
    root_id: str
    split: str
    orbit_hash: str
    world_spec: WorldSpec


@dataclass(frozen=True)
class ProbeHeadSpec:
    """One config-bound balanced-probe artifact.

    ``path`` is resolved from the experiment root (or an explicitly supplied
    runtime directory), while the identity and lifecycle status always come
    from ``config/experiment.json``.
    """

    seed: int
    path: Path
    sha256: str | None
    status: str


def default_experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_experiment_config(
    experiment_root: str | Path | None = None,
) -> dict[str, Any]:
    root = (
        default_experiment_root()
        if experiment_root is None
        else Path(experiment_root).resolve()
    )
    config = read_json(root / "config" / "experiment.json")
    validate_experiment_config(config)
    return config


def configured_probe_heads(
    config: Mapping[str, Any],
    *,
    experiment_root: str | Path | None = None,
    require_frozen: bool = False,
    runtime_directory: str | Path | None = None,
) -> tuple[ProbeHeadSpec, ...]:
    """Parse the sole v2 probe-head contract from the machine config.

    Pending identities are valid while preparing data or running pure
    contract tests.  A real visual closed-loop run calls this function with
    ``require_frozen=True`` and therefore cannot start until all three
    selected head hashes are recorded.
    """

    visual = config.get("visual_observer")
    probe = visual.get("probe") if isinstance(visual, Mapping) else None
    heads = probe.get("heads") if isinstance(probe, Mapping) else None
    if not isinstance(heads, list) or len(heads) != len(PROBE_SEEDS):
        raise ValueError(
            f"probe heads must contain exactly {len(PROBE_SEEDS)} records"
        )

    root = (
        default_experiment_root()
        if experiment_root is None
        else Path(experiment_root).resolve()
    )
    runtime_root = (
        None
        if runtime_directory is None
        else Path(runtime_directory).resolve()
    )
    by_seed: dict[int, ProbeHeadSpec] = {}
    for index, item in enumerate(heads):
        if not isinstance(item, Mapping):
            raise ValueError(f"probe heads[{index}] must be an object")
        seed = item.get("seed")
        configured_path = item.get("path")
        digest = item.get("sha256")
        status = item.get("status")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"probe heads[{index}].seed must be an integer")
        if seed in by_seed:
            raise ValueError(f"duplicate probe head seed: {seed}")
        if not isinstance(configured_path, str) or not configured_path:
            raise ValueError(f"probe heads[{index}].path must be non-empty")
        relative_path = Path(configured_path)
        if runtime_root is not None:
            path = runtime_root / relative_path.name
        elif relative_path.is_absolute():
            path = relative_path
        else:
            path = root / relative_path

        if status == "pending_fixed_training":
            if digest is not None:
                raise ValueError(
                    "pending probe head must not claim a SHA-256 identity"
                )
        elif status == "frozen_selected":
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ValueError(
                    "frozen_selected probe head requires a lower-case SHA-256"
                )
        else:
            raise ValueError(
                "probe head status must be pending_fixed_training or "
                "frozen_selected"
            )
        by_seed[seed] = ProbeHeadSpec(
            seed=seed,
            path=path.resolve(),
            sha256=None if digest is None else str(digest),
            status=str(status),
        )

    if tuple(sorted(by_seed)) != PROBE_SEEDS:
        raise ValueError(f"probe head seeds must be exactly {PROBE_SEEDS}")
    ordered = tuple(by_seed[seed] for seed in PROBE_SEEDS)
    if len({item.path for item in ordered}) != len(ordered):
        raise ValueError("each probe seed must resolve to a distinct head path")
    if require_frozen and any(
        item.status != "frozen_selected" or item.sha256 is None
        for item in ordered
    ):
        raise ValueError(
            "visual closed-loop run requires all probe heads to have "
            "status=frozen_selected and config-bound SHA-256 identities"
        )
    return ordered


def validate_experiment_config(config: Mapping[str, Any]) -> None:
    """Validate the runner-relevant contract without inventing new settings."""

    if not isinstance(config.get("protocol_id"), str):
        raise ValueError("config protocol_id must be a string")
    if tuple(config.get("rule_ids", ())) != tuple(rule.rule_id for rule in RULES):
        raise ValueError("config rule_ids must be exactly C0-C3")
    expected_legacy_actions = tuple(action.value for action in LegacyAction)
    expected_oracle_actions = tuple(action.value for action in OracleAction)
    expected_action_map = dict(
        zip(expected_legacy_actions, expected_oracle_actions, strict=True)
    )
    action_contract = config.get("action_contract")
    if not isinstance(action_contract, Mapping) or (
        tuple(action_contract.get("oracle_ids", ())) != expected_oracle_actions
        or tuple(action_contract.get("legacy_replay_ids", ()))
        != expected_legacy_actions
        or action_contract.get("legacy_to_oracle") != expected_action_map
    ):
        raise ValueError(
            "action_contract must exactly map legacy upper-case actions to "
            "the Oracle lower-case enum"
        )
    configured_conditions = tuple(
        item.get("condition_id")
        for item in config.get("conditions", ())
        if isinstance(item, Mapping)
    )
    if configured_conditions != CONDITIONS:
        raise ValueError(f"config conditions must be exactly {CONDITIONS}")
    state_contract = config.get("state_contract")
    expected_static = (
        "walls",
        "red_switch",
        "blue_switch",
        "red_door",
        "blue_door",
        "goal",
        "agent_start",
    )
    expected_dynamic = (
        "agent_position",
        "red_door_state",
        "blue_door_state",
    )
    if not isinstance(state_contract, Mapping) or (
        state_contract.get("grid_size") != GRID_SIZE
        or tuple(state_contract.get("exact_static_fields", ())) != expected_static
        or tuple(state_contract.get("visual_dynamic_fields", ())) != expected_dynamic
        or state_contract.get("termination_source")
        != "public_environment_status"
        or state_contract.get("visual_static_predictions_are_diagnostic_only")
        is not True
        or state_contract.get("one_visual_inference_per_environment_step")
        is not True
        or any(
            state_contract.get(field) is not False
            for field in (
                "ground_truth_dynamic_repair",
                "temporal_smoothing",
                "legal_state_projection",
                "top_k_recovery",
                "seed_ensemble",
            )
        )
    ):
        raise ValueError("state_contract differs from the implemented J0.5 boundary")

    visual = config.get("visual_observer")
    if not isinstance(visual, Mapping):
        raise ValueError("visual_observer must be an object")
    encoder = visual.get("encoder")
    probe = visual.get("probe")
    if not isinstance(encoder, Mapping) or not isinstance(probe, Mapping):
        raise ValueError("visual encoder and probe contracts must be objects")
    expected_renderer_id = DEFAULT_RENDERER_CONFIG["profiles"]["salient"][
        "renderer_id"
    ]
    if (
        visual.get("visual_condition_id") != VISUAL_CONDITION_ID
        or visual.get("renderer_id") != expected_renderer_id
        or visual.get("render_resolution") != 896
        or visual.get("model_input_size") != MODEL_INPUT_SIZE
        or tuple(visual.get("native_patch_grid", ())) != NATIVE_PATCH_GRID
        or tuple(visual.get("fixed_pool_grid", ())) != POOL_GRID
        or visual.get("pool_device") != "cpu"
        or visual.get("feature_cache_dtype") != "float16"
        or encoder.get("model_id") != VJEPA_MODEL_ID
        or encoder.get("source_commit") != VJEPA_SOURCE_COMMIT
        or encoder.get("checkpoint_sha256") != VJEPA_CHECKPOINT_SHA256
        or encoder.get("checkpoint_key") != VJEPA_CHECKPOINT_KEY
        or encoder.get("frozen") is not True
        or probe.get("type") != "shared_spatial_linear"
        or probe.get("output_channels") != OUTPUT_CHANNELS
        or probe.get("frozen") is not True
        or tuple(probe.get("seeds", ())) != PROBE_SEEDS
    ):
        raise ValueError(
            "visual_observer config differs from the frozen implementation"
        )
    configured_probe_heads(config)
    execution = config.get("execution_policy")
    if not isinstance(execution, Mapping):
        raise ValueError("execution_policy must be an object")
    if execution.get("performance_gate") is not False:
        raise ValueError("J0.5 must not contain a performance gate")
    if execution.get("complete_fixed_denominators") is not True:
        raise ValueError("J0.5 must require fixed complete denominators")
    if (
        execution.get("continue_all_prespecified_stages_regardless_of_score")
        is not True
    ):
        raise ValueError("J0.5 must continue regardless of model score")
    closed_loop = config.get("closed_loop")
    if not isinstance(closed_loop, Mapping) or (
        closed_loop.get("experiment_search_horizon") != SEARCH_HORIZON
        or closed_loop.get("max_actions_per_episode") != MAX_ACTIONS
        or closed_loop.get("execute_one_action_then_reobserve") is not True
        or closed_loop.get("candidate_rule_update")
        != "exact_one_step_transition_match"
        or closed_loop.get("planner") != "deterministic_bfs"
    ):
        raise ValueError("closed_loop config differs from the implemented Oracle")
    configured_stages = {
        item.get("stage_id"): item
        for item in config.get("stages", ())
        if isinstance(item, Mapping)
    }
    for split, count in SPLIT_COUNTS.items():
        if configured_stages.get(split, {}).get("root_count") != count:
            raise ValueError(f"{split} root_count differs from layout generator")
    expected_success = {
        "symbolic_full_rule": "environment_success",
        "symbolic_state_only": "environment_success_and_rule_exact",
        "visual_full_rule": "environment_success",
        "visual_state_only": "environment_success_and_rule_exact",
    }
    if config.get("analysis", {}).get("condition_success_definition") != expected_success:
        raise ValueError("condition_success_definition differs from J0.5 contract")


def stage_config(
    config: Mapping[str, Any],
    stage_id: str,
) -> Mapping[str, Any]:
    matches = [
        item
        for item in config.get("stages", ())
        if isinstance(item, Mapping) and item.get("stage_id") == stage_id
    ]
    if len(matches) != 1:
        raise ValueError(f"unknown or duplicate stage_id: {stage_id}")
    return matches[0]


def _smoke_roots(config: Mapping[str, Any]) -> tuple[StageRoot, ...]:
    stage = stage_config(config, "canonical_smoke")
    scenarios = make_scenarios()
    scenario_ids = stage.get("scenario_ids")
    if not isinstance(scenario_ids, list):
        raise ValueError("canonical_smoke scenario_ids must be a list")
    roots = tuple(
        StageRoot(
            root_id=str(scenario_id),
            split="canonical_smoke",
            orbit_hash=canonical_orbit_hash(scenarios[str(scenario_id)].spec),
            world_spec=scenarios[str(scenario_id)].spec,
        )
        for scenario_id in scenario_ids
    )
    if len(roots) != stage.get("root_count"):
        raise ValueError("canonical_smoke root_count differs from scenario_ids")
    return roots


def load_stage_roots(
    config: Mapping[str, Any],
    stage_id: str,
    roots_path: str | Path | None = None,
) -> tuple[StageRoot, ...]:
    """Load generated roots or the built-in integration smoke roots."""

    stage = stage_config(config, stage_id)
    if stage_id == "canonical_smoke":
        if roots_path is not None:
            raise ValueError("canonical_smoke uses built-in scenarios, not --roots")
        return _smoke_roots(config)
    if stage_id not in {"dev", "confirmation"}:
        raise ValueError(
            "four-condition execution supports canonical_smoke, dev, confirmation"
        )
    if roots_path is None:
        raise ValueError(f"{stage_id} requires a roots JSONL path")
    records = read_roots_jsonl(roots_path)
    if any(record.split != stage_id for record in records):
        raise ValueError(f"{roots_path} contains the wrong split")
    if len(records) != stage.get("root_count"):
        raise ValueError(
            f"{stage_id} requires {stage.get('root_count')} roots, got {len(records)}"
        )
    expected_seed = stage.get("generation_seed")
    if any(record.generation_seed != expected_seed for record in records):
        raise ValueError(f"{stage_id} generation seed differs from config")
    return tuple(
        StageRoot(
            root_id=record.root_id,
            split=record.split,
            orbit_hash=record.orbit_hash,
            world_spec=record.world_spec,
        )
        for record in records
    )


def root_manifest_sha256(
    roots: Iterable[StageRoot],
    roots_path: str | Path | None,
) -> str:
    if roots_path is not None:
        return sha256_file(Path(roots_path))
    payload = [
        {
            "root_id": root.root_id,
            "split": root.split,
            "orbit_hash": root.orbit_hash,
            "world_spec": world_spec_to_dict(root.world_spec),
        }
        for root in roots
    ]
    canonical = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _condition_contracts(
    config: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    return {
        str(item["condition_id"]): item
        for item in config["conditions"]
        if isinstance(item, Mapping)
    }


def _unique_observations(
    result: VisualRunResult,
    standalone: ObservationRecord | None = None,
) -> tuple[ObservationRecord, ...]:
    by_step: dict[int, ObservationRecord] = {}
    for event in result.trace:
        for record in (event.observed_before, event.observed_after):
            previous = by_step.get(record.step_index)
            if previous is not None and previous.png_sha256 != record.png_sha256:
                raise RuntimeError(
                    "one environment step produced multiple visual frames"
                )
            by_step[record.step_index] = record
    if result.terminal_observation is not None:
        record = result.terminal_observation
        previous = by_step.get(record.step_index)
        if previous is not None and previous.png_sha256 != record.png_sha256:
            raise RuntimeError("terminal observation differs at the same step")
        by_step[record.step_index] = record
    if standalone is not None:
        previous = by_step.get(standalone.step_index)
        if previous is not None and previous.png_sha256 != standalone.png_sha256:
            raise RuntimeError("standalone observation differs at the same step")
        by_step[standalone.step_index] = standalone
    return tuple(by_step[index] for index in sorted(by_step))


def summarize_observations(
    result: VisualRunResult,
    standalone: ObservationRecord | None = None,
) -> dict[str, Any]:
    records = _unique_observations(result, standalone)
    if not records and result.observer_calls:
        raise RuntimeError("observer calls were made but no observations were logged")
    error_steps = [
        record.step_index
        for record in records
        if not record.valid or not record.dynamic_correct["dynamic_exact"]
    ]
    first_error = min(error_steps) if error_steps else None
    later_records = (
        ()
        if first_error is None
        else tuple(record for record in records if record.step_index > first_error)
    )
    fields = (
        "agent_position",
        "red_door_state",
        "blue_door_state",
        "dynamic_exact",
    )
    seven_fields = (
        "agent_position",
        "red_switch_position",
        "blue_switch_position",
        "red_door_position",
        "red_door_state",
        "blue_door_position",
        "blue_door_state",
        "state_exact",
    )
    return {
        "observation_count": len(records),
        "valid_observation_count": sum(record.valid for record in records),
        "invalid_observation_count": sum(not record.valid for record in records),
        "dynamic_correct_counts": {
            field: sum(record.dynamic_correct[field] for record in records)
            for field in fields
        },
        "seven_field_correct_counts": {
            field: sum(record.seven_field_correct[field] for record in records)
            for field in seven_fields
        },
        "first_visual_error_step": first_error,
        "perception_recovers_after_first_error": (
            None
            if first_error is None
            else any(
                record.valid and record.dynamic_correct["dynamic_exact"]
                for record in later_records
            )
        ),
        "task_succeeds_after_visual_error": (
            None if first_error is None else result.task_success
        ),
        "contexts": {
            context: sum(record.context == context for record in records)
            for context in (
                "ordinary_cell",
                "on_switch",
                "just_left_switch",
                "after_door_change",
            )
        },
    }


def _base_row(
    *,
    config: Mapping[str, Any],
    stage: Mapping[str, Any],
    root: StageRoot,
    rule: Rule,
    condition: str,
    probe_seed: int | None,
    manifest_sha256: str,
    freeze_sha256: str | None,
) -> dict[str, Any]:
    contract = _condition_contracts(config)[condition]
    return {
        "schema_version": RAW_RESULT_SCHEMA_VERSION,
        "protocol_id": config["protocol_id"],
        "stage_id": stage["stage_id"],
        "evidence_role": stage["evidence_role"],
        "may_support_confirmation_claim": stage["may_support_confirmation_claim"],
        "root_id": root.root_id,
        "root_split": root.split,
        "root_orbit_hash": root.orbit_hash,
        "root_manifest_sha256": manifest_sha256,
        "actual_rule_id": rule.rule_id,
        "condition_id": condition,
        "probe_seed": probe_seed,
        "input_dynamic_source": contract["dynamic_state_source"],
        "input_rule_source": contract["rule_source"],
        "success_scoring_source": "true_environment_terminated",
        "scientific_freeze_bundle_sha256": freeze_sha256,
    }


def _run_symbolic_row(
    *,
    config: Mapping[str, Any],
    stage: Mapping[str, Any],
    root: StageRoot,
    rule: Rule,
    condition: str,
    manifest_sha256: str,
    freeze_sha256: str | None,
) -> dict[str, Any]:
    environment = HiddenRuleEnvironment(root.world_spec, rule)
    max_actions = int(config["closed_loop"]["max_actions_per_episode"])
    if condition == "symbolic_full_rule":
        run = run_full_rule_oracle(environment, rule, max_actions)
        rule_exact: bool | None = None
        joint_success: bool | None = None
        inferred_rule_id: str | None = None
    elif condition == "symbolic_state_only":
        run = run_state_only_oracle(
            environment,
            int(config["closed_loop"]["experiment_search_horizon"]),
            max_actions,
        )
        inferred_rule_id = run.inferred_rule_id
        rule_exact = inferred_rule_id == rule.rule_id
        joint_success = run.success and rule_exact
    else:
        raise ValueError(f"not a symbolic condition: {condition}")
    row = _base_row(
        config=config,
        stage=stage,
        root=root,
        rule=rule,
        condition=condition,
        probe_seed=None,
        manifest_sha256=manifest_sha256,
        freeze_sha256=freeze_sha256,
    )
    row.update(
        {
            "task_success": run.success,
            "condition_success": (
                run.success if condition == "symbolic_full_rule"
                else bool(joint_success)
            ),
            "inferred_rule_id": inferred_rule_id,
            "rule_exact": rule_exact,
            "joint_success": joint_success,
            "identification_actions": run.identification_actions,
            "goal_actions": run.goal_actions,
            "total_actions": run.total_actions,
            "failure_reason": run.failure_reason,
            "observer_calls": 0,
            "true_final_state": state_to_dict(environment.state),
            "observation_summary": None,
            "trace": [event.to_dict() for event in run.trace],
        }
    )
    return row


def _run_visual_row(
    *,
    config: Mapping[str, Any],
    stage: Mapping[str, Any],
    root: StageRoot,
    rule: Rule,
    condition: str,
    seed: int,
    observer: MultiSeedObserver,
    manifest_sha256: str,
    freeze_sha256: str | None,
) -> dict[str, Any]:
    visual = config["visual_observer"]
    session = PerceptionSession(
        root.world_spec,
        rule,
        observer,
        seed,
        renderer="salient",
        resolution=int(visual["render_resolution"]),
    )
    max_actions = int(config["closed_loop"]["max_actions_per_episode"])
    if condition == "visual_full_rule":
        result = run_visual_full_rule(
            session,
            rule,
            root_id=root.root_id,
            max_actions=max_actions,
        )
    elif condition == "visual_state_only":
        result = run_visual_state_only(
            session,
            rule,
            root_id=root.root_id,
            search_horizon=int(
                config["closed_loop"]["experiment_search_horizon"]
            ),
            max_actions=max_actions,
        )
    else:
        raise ValueError(f"not a visual condition: {condition}")
    row = _base_row(
        config=config,
        stage=stage,
        root=root,
        rule=rule,
        condition=condition,
        probe_seed=seed,
        manifest_sha256=manifest_sha256,
        freeze_sha256=freeze_sha256,
    )
    row.update(result.to_dict(include_trace=True))
    row["condition_id"] = row.pop("condition")
    row["probe_seed"] = row.pop("seed")
    row["condition_success"] = (
        result.task_success
        if condition == "visual_full_rule"
        else bool(result.joint_success)
    )
    row["true_final_state"] = state_to_dict(session.true_state_for_scoring)
    standalone = None
    if result.observer_calls and not _unique_observations(result):
        # Initial invalid/no-plan failures have no action trace.  Re-reading
        # the session hits the same-step cache and preserves that raw visual
        # prediction without another encoder invocation.
        standalone = session.observe()
    row["standalone_observation"] = (
        None if standalone is None else standalone.to_dict()
    )
    row["observation_summary"] = summarize_observations(result, standalone)
    return row


def iter_stage_rows(
    *,
    config: Mapping[str, Any],
    stage_id: str,
    roots: Iterable[StageRoot],
    observer: MultiSeedObserver,
    manifest_sha256: str,
    freeze_sha256: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield the complete fixed four-condition design in deterministic order."""

    validate_experiment_config(config)
    stage = stage_config(config, stage_id)
    if tuple(stage.get("condition_ids", ())) != CONDITIONS:
        raise ValueError(f"{stage_id} does not specify the four J0.5 conditions")
    materialized = tuple(roots)
    if len(materialized) != stage.get("root_count"):
        raise ValueError(
            f"{stage_id} expected {stage.get('root_count')} roots, "
            f"got {len(materialized)}"
        )
    seeds = tuple(config["visual_observer"]["probe"]["seeds"])
    for root in materialized:
        for rule in RULES:
            for condition in CONDITIONS:
                if condition in SYMBOLIC_CONDITIONS:
                    yield _run_symbolic_row(
                        config=config,
                        stage=stage,
                        root=root,
                        rule=rule,
                        condition=condition,
                        manifest_sha256=manifest_sha256,
                        freeze_sha256=freeze_sha256,
                    )
                else:
                    for seed in seeds:
                        yield _run_visual_row(
                            config=config,
                            stage=stage,
                            root=root,
                            rule=rule,
                            condition=condition,
                            seed=seed,
                            observer=observer,
                            manifest_sha256=manifest_sha256,
                            freeze_sha256=freeze_sha256,
                        )


def run_stage_to_jsonl(
    *,
    experiment_root: str | Path,
    stage_id: str,
    output_path: str | Path,
    observer: MultiSeedObserver,
    roots_path: str | Path | None = None,
    freeze_manifest_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run a complete stage, preserving but never accepting partial output."""

    root = Path(experiment_root).resolve()
    config = load_experiment_config(root)
    stage = stage_config(config, stage_id)
    freeze_sha256: str | None = None
    if stage_id == "confirmation":
        if freeze_manifest_path is None:
            raise ValueError("confirmation run requires a scientific freeze")
        freeze = verify_scientific_freeze(root, freeze_manifest_path)
        freeze_sha256 = str(freeze["bundle_sha256"])
    elif freeze_manifest_path is not None:
        raise ValueError(
            "scientific freeze belongs after dev and is only attached to "
            "confirmation results"
        )

    # Pure row-generation tests may exercise ``iter_stage_rows`` while probe
    # training is pending.  A persisted closed-loop stage is formal execution
    # and must be bound to the selected v2 head identities.
    configured_probe_heads(
        config,
        experiment_root=root,
        require_frozen=True,
    )
    roots = load_stage_roots(config, stage_id, roots_path)
    manifest_sha = root_manifest_sha256(roots, roots_path)
    destination = Path(output_path).resolve()
    partial = destination.with_name(destination.name + ".partial")
    if not overwrite and (destination.exists() or partial.exists()):
        raise FileExistsError(
            f"result or partial result already exists: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        destination.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)

    row_count = 0
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        for row in iter_stage_rows(
            config=config,
            stage_id=stage_id,
            roots=roots,
            observer=observer,
            manifest_sha256=manifest_sha,
            freeze_sha256=freeze_sha256,
        ):
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            handle.flush()
            row_count += 1
    expected = int(stage["root_count"]) * 4 * (2 + 2 * 3)
    if row_count != expected:
        raise RuntimeError(f"runner wrote {row_count} rows, expected {expected}")
    partial.replace(destination)
    return {
        "protocol_id": config["protocol_id"],
        "stage_id": stage_id,
        "output_path": str(destination),
        "row_count": row_count,
        "root_count": len(roots),
        "root_manifest_sha256": manifest_sha,
        "scientific_freeze_bundle_sha256": freeze_sha256,
    }
