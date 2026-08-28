"""Strict loader for the single Stage 4 machine-readable fact source."""

from __future__ import annotations

import json
import sysconfig
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .contracts import ContractError, canonical_sha256

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_CONFIG = PACKAGE_ROOT / "config" / "experiment.json"
_INSTALLED_CONFIG = (
    Path(sysconfig.get_path("data")) / "share" / "switchdoor-stage4" / "config" / "experiment.json"
)
DEFAULT_CONFIG_PATH = _SOURCE_CONFIG if _SOURCE_CONFIG.is_file() else _INSTALLED_CONFIG
SPLITS = ("train", "validation", "confirmation", "reserved_smoke")
LEARNED_ARMS = ("oracle_rule_jepa", "rule_blind_jepa")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be an object")
    return value


def _array(value: Any, label: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ContractError(f"{label} must be an array")
    return value


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{label} must be an integer")
    return value


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    if _integer(value.get("schema_version"), "schema_version") != 1:
        raise ContractError("schema_version must equal 1")
    if value.get("protocol_id") != "switchdoor-stage4-oracle-rule-action-jepa-planner-v1":
        raise ContractError("Stage 4 protocol_id changed")
    if value.get("protocol_status") != "FROZEN_DESIGN_NO_FORMAL_RESULT":
        raise ContractError("the source config must not claim a formal result")
    if value.get("machine_fact_source") != "config/experiment.json":
        raise ContractError("experiment.json must remain the only machine fact source")

    environment = _object(value.get("environment"), "environment")
    if environment.get("protocol_id") != "switchdoor-three-level-generator-v1":
        raise ContractError("environment protocol changed")
    if (
        environment.get("config_sha256")
        != "ba15d843c8a47c50f3b1606f2d214379d85fd21ebdb6fb9423d474fd13a5b843"
    ):
        raise ContractError("registered environment configuration changed")
    if environment.get("mappings") != ["same_color", "cross_color"]:
        raise ContractError("registered mappings changed")
    if environment.get("actions") != [
        "MOVE_UP",
        "MOVE_DOWN",
        "MOVE_LEFT",
        "MOVE_RIGHT",
        "INTERACT",
    ]:
        raise ContractError("registered action order changed")
    if environment.get("exact_engine_allowed_in_model_or_planner_inference") is not False:
        raise ContractError("the exact engine cannot enter learned inference")

    population = _object(value.get("population"), "population")
    if list(_array(population.get("split_order"), "split_order")) != list(SPLITS):
        raise ContractError("split order changed")
    counts = _object(population.get("root_counts"), "root_counts")
    expected_counts = {"train": 256, "validation": 64, "confirmation": 128, "reserved_smoke": 8}
    if dict(counts) != expected_counts:
        raise ContractError("registered root counts changed")
    levels = _object(population.get("level_counts"), "level_counts")
    for split in SPLITS:
        split_levels = _object(levels.get(split), f"level_counts.{split}")
        if set(split_levels) != {"L1", "L2", "L3"}:
            raise ContractError(f"{split} must contain L1, L2 and L3 counts")
        if sum(_integer(item, f"{split} level count") for item in split_levels.values()) != counts[split]:
            raise ContractError(f"{split} level counts do not equal its root count")
    if _object(levels["confirmation"], "confirmation levels").get("L1") != 0:
        raise ContractError("formal action roots must have a registered rule-dependent fork")
    if population.get("independent_unit") != "canonical_single_level_topology_orbit":
        raise ContractError("independent unit changed")
    if population.get("visual_twins_per_root") != 2:
        raise ContractError("visual-twin denominator changed")
    manifests = _object(
        population.get("registered_manifest_sha256"),
        "population.registered_manifest_sha256",
    )
    if set(manifests) != set(SPLITS):
        raise ContractError("registered dataset-manifest split roster changed")
    for split in SPLITS:
        split_hashes = _object(manifests[split], f"registered manifests for {split}")
        if set(split_hashes) != {"root", "transition_semantic"} or any(
            not isinstance(item, str)
            or len(item) != 64
            or any(character not in "0123456789abcdef" for character in item)
            for item in split_hashes.values()
        ):
            raise ContractError(f"registered {split} manifest identity is invalid")

    cube = _object(value.get("causal_cube"), "causal_cube")
    if (
        cube.get("rows_per_root") != 60
        or cube.get("decision_cells_per_eligible_root") != 8
    ):
        raise ContractError("causal-cube denominator changed")
    fixed = _object(value.get("fixed_denominator"), "fixed_denominator")
    expected_rows = {split: int(counts[split]) * 60 for split in SPLITS}
    if dict(_object(fixed.get("transition_rows"), "transition_rows")) != expected_rows:
        raise ContractError("transition-row denominator is inconsistent")
    training = _object(value.get("training"), "training")
    seeds = list(_array(training.get("seeds"), "seeds"))
    if len(seeds) != 3 or any(_integer(seed, "training seed") < 0 for seed in seeds):
        raise ContractError("exactly three non-negative training seeds are required")
    if (
        training.get("predictor_jobs") != 6
        or training.get("shared_value_jobs") != 3
        or training.get("epochs") != 20
        or training.get("batch_size") != 128
        or training.get("predictor_samples_per_epoch") != expected_rows["train"]
        or training.get("predictor_optimizer_updates_total_per_job") != 2400
    ):
        raise ContractError("registered training job or update budget changed")
    residual_scale = _object(
        training.get("predictor_residual_scale"), "training.predictor_residual_scale"
    )
    if dict(residual_scale) != {
        "formula": "sqrt(sum(delta_squared_for_included_rows) / count_all_latent_elements_in_included_rows)",
        "row_inclusion": "include a train transition iff at least one cached float16 next-minus-current latent element is exactly nonzero",
        "included_row_elements": "all 49x768 elements, including zero elements, contribute to the denominator",
        "split": "train_only",
    }:
        raise ContractError("predictor residual-scale definition changed")
    if fixed.get("learned_confirmation_decision_cells") != 128 * 3 * 2 * 8:
        raise ContractError("learned confirmation cell denominator changed")

    encoder = _object(value.get("encoder"), "encoder")
    if encoder.get("output_shape") != [49, 768] or encoder.get("frozen") is not True:
        raise ContractError("frozen V-JEPA latent contract changed")
    if encoder.get("source_model_tree_must_match_commit") is not True:
        raise ContractError("V-JEPA source-tree identity check changed")
    factory = _object(encoder.get("model_factory_kwargs"), "encoder.model_factory_kwargs")
    if dict(factory) != {
        "patch_size": 16,
        "img_size": [384, 384],
        "num_frames": 64,
        "tubelet_size": 2,
        "use_sdpa": True,
        "use_SiLU": False,
        "wide_SiLU": True,
        "uniform_power": False,
        "use_rope": True,
        "img_temporal_dim_size": 1,
        "interpolate_rope": True,
        "n_output_distillation": 1,
    }:
        raise ContractError("registered V-JEPA model factory changed")
    preprocess = _object(encoder.get("preprocess"), "encoder.preprocess")
    if dict(preprocess) != {
        "convert_mode": "RGB",
        "resize_short_side": 384,
        "resize_interpolation": "bilinear",
        "center_crop": [384, 384],
        "tensor_scale": "uint8_to_unit_float",
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
        "clip_frames": 1,
    }:
        raise ContractError("registered V-JEPA preprocessing changed")
    if encoder.get("pooling") != "adaptive_average_pool_2d":
        raise ContractError("registered V-JEPA pooling changed")
    predictor = _object(value.get("predictor"), "predictor")
    if predictor.get("input_allowlist") != [
        "current_vjepa_latent",
        "candidate_action",
        "typed_rule_condition",
    ]:
        raise ContractError("predictor input allowlist changed")
    if predictor.get("rule_embedding_values") != [
        "same_color",
        "cross_color",
        "blind_constant",
    ]:
        raise ContractError("capacity-matched blind condition changed")
    if (
        predictor.get("condition_fusion")
        != "broadcast_add_joint_action_rule_condition_to_each_spatial_token"
    ):
        raise ContractError("predictor condition-fusion contract changed")
    arms = list(_array(value.get("arms"), "arms"))
    if [row.get("arm_id") for row in arms if isinstance(row, Mapping)] != list(LEARNED_ARMS):
        raise ContractError("learned arms changed")

    planner = _object(value.get("planner"), "planner")
    if planner.get("recursive_latent_rollout") is not False:
        raise ContractError("Stage 4 permits only one-step latent prediction")
    if planner.get("receives_oracle_rule_exact_successor_gold_action_or_private_state") is not False:
        raise ContractError("planner input firewall changed")
    evaluation = _object(value.get("evaluation"), "evaluation")
    if evaluation.get("primary_contrast") != "oracle_rule_jepa_minus_rule_blind_jepa":
        raise ContractError("primary contrast changed")
    bootstrap = _object(evaluation.get("bootstrap"), "bootstrap")
    if bootstrap.get("unit") != "canonical_topology_root" or bootstrap.get("draws") != 10000:
        raise ContractError("root-first bootstrap changed")
    if list(_array(evaluation.get("mandatory_support"), "mandatory_support")) != [
        "decoder_free_bidirectional_rule_twin_assignment",
        "strict_eight_cell_joint_first_action_exact",
        "absolute_successor_prediction_vs_rule_blind_and_copy_current",
        "informative_to_neutral_rule_contrast_selectivity",
        "five_action_successor_class_assignment_noncollapse",
        "open_closed_state_donor_assignment",
        "real_next_latent_value_ceiling",
    ]:
        raise ContractError("mandatory support roster changed")
    if list(_array(evaluation.get("result_states"), "result_states")) != [
        "INVALID_EXECUTION_CONTRACT",
        "INDETERMINATE_READOUT_BOTTLENECK",
        "VALID_NEGATIVE_FULL_APPROX_BLIND",
        "LATENT_POSITIVE_ACTION_NEGATIVE_BRIDGE_BOTTLENECK",
        "ACTION_POSITIVE_LATENT_NEGATIVE_SHORTCUT",
        "CORE_POSITIVE_PROMOTION_SUPPORT_INCOMPLETE",
        "QUALIFIED_ORACLE_RULE_JEPA_BRIDGE",
    ]:
        raise ContractError("automatic result-state roster changed")
    confirmation = _object(value.get("confirmation_policy"), "confirmation_policy")
    if (
        confirmation.get("formal_runs") != 1
        or confirmation.get("retune_after_exposure") is not False
        or confirmation.get("selective_rerun") is not False
    ):
        raise ContractError("confirmation isolation changed")
    if not _array(value.get("validity_fail_closed"), "validity_fail_closed"):
        raise ContractError("validity checks cannot be empty")
    if not isinstance(value.get("claim_boundary"), str) or not value["claim_boundary"]:
        raise ContractError("claim boundary is missing")
    return dict(value)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = DEFAULT_CONFIG_PATH if path is None else Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot load Stage 4 config: {source}") from exc
    if not isinstance(value, Mapping):
        raise ContractError("Stage 4 config must contain one JSON object")
    return validate_config(value)


def scientific_config_sha256(path: str | Path | None = None) -> str:
    return canonical_sha256(load_config(path))


def experiment_root() -> Path:
    return PACKAGE_ROOT


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "LEARNED_ARMS",
    "PACKAGE_ROOT",
    "SPLITS",
    "experiment_root",
    "load_config",
    "scientific_config_sha256",
    "validate_config",
]
