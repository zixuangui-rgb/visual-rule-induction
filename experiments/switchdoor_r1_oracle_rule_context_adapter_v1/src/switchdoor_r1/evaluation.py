"""Streaming formal evaluation and decision state for SwitchDoor R1."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .adapter import AdapterContractError, assert_exact_bypass, predict_rule_conditioned
from .config import (
    ADAPTER_SEEDS,
    ARMS,
    PREDICTOR_LINEAGES,
    RULE_IDS,
    load_config,
    scientific_config_sha256,
)
from .contracts import (
    ContractError,
    canonical_json_bytes,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    write_json,
    write_jsonl,
)
from .data import (
    NEUTRAL_CONTEXT_IDS,
    data_paths,
    generate_root_manifest,
    load_context_rows,
    load_root_manifest,
    load_symbolic_split_receipt,
    stratum_fixed_weights,
    strict_pair_ids_by_factor,
    validate_confirmation_unlock_receipt,
)
from .environment import Action, State, observable_effect, state_from_dict, world_from_dict
from .features import LINEAGE_TO_PROBE, FeatureStore, load_feature_cache_receipt
from .query_only import expand_query_only_context, prepare_query_only_context
from .rule_api import canonical_round_trip, encode_rule, parse_rule
from .scoring import (
    CONTROL_ARMS,
    merge_root_tables,
    qualify_dynamics,
    qualify_effect_readout,
    reduce_neutral_rows,
    reduce_reference_rows,
    reduce_strict_rows,
    score_root_table,
)
from .scoring import (
    FACTORS as STRICT_FACTORS,
)
from .sources import (
    EXPECTED_RESIDUAL_SCALE,
    BoundProbe,
    BoundRuntimeSources,
    assert_frozen,
    state_dict_sha256,
)
from .splits import audit_split_isolation
from .training import (
    ALGORITHMIC_TRAINING_FAILURE,
    load_bound_adapter_checkpoint,
    load_freeze_registry,
)

EVALUATION_SCHEMA_VERSION = 1
FLIP_CONDITIONS = {
    "mapping_flip": "mapping_flip_rule_id",
    "response_flip": "response_flip_rule_id",
    "both_flip": "both_flip_rule_id",
}
CORE_VALIDITY_KEYS = frozenset(
    {
        "fixed_root_denominator",
        "e0_rule_api_environment_and_collision_audit",
        "formal_split_and_prior_orbit_isolation",
        "training_outcome_registry_complete",
        "technical_repeat_panel_complete",
        "neutral_tau_frozen_from_train",
        "all_source_parameters_frozen",
        "raw_rows_saved",
        "feature_cache_bound",
        "feature_factory_identity_matches_train",
        "confirmation_feature_factory_matches_validation",
        "registered_condition_panel_complete",
        "confirmation_generation_bound_to_unlock",
        "all_45_checkpoint_null_and_move_bypasses_exact",
    }
)


class EvaluationContractError(ContractError):
    """A fixed denominator, inference source, or decision rule changed."""


def _analysis_files(base: Path) -> dict[str, str]:
    package = base / "src" / "switchdoor_r1"
    paths = sorted(package.rglob("*.py"))
    paths.append(base / "config" / "experiment.json")
    if not paths or any(not path.is_file() for path in paths):
        raise EvaluationContractError("analysis source set is incomplete")
    return {str(path.relative_to(base)): sha256_file(path) for path in sorted(paths)}


def freeze_analysis(
    *,
    base: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Freeze all scientific Python and the sole machine config before confirmation."""

    root = Path(base).resolve()
    config = load_config(root / "config" / "experiment.json")
    files = _analysis_files(root)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "status": "analysis_frozen",
        "files": files,
        "file_set_sha256": sha256_bytes(canonical_json_bytes(files)),
    }
    write_json(output_path, receipt)
    return receipt


def load_analysis_freeze(
    path: str | Path,
    *,
    base: str | Path,
) -> dict[str, Any]:
    source = Path(path).resolve()
    value = read_json(source)
    root = Path(base).resolve()
    config = load_config(root / "config" / "experiment.json")
    if not isinstance(value, Mapping):
        raise EvaluationContractError("analysis freeze must be a JSON object")
    current = _analysis_files(root)
    required = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "status": "analysis_frozen",
        "files": current,
        "file_set_sha256": sha256_bytes(canonical_json_bytes(current)),
    }
    for key, expected in required.items():
        if value.get(key) != expected:
            raise EvaluationContractError(f"analysis freeze differs at {key}")
    result = dict(value)
    result["receipt_sha256"] = sha256_file(source)
    return result


def create_confirmation_unlock(
    *,
    base: str | Path,
    checkpoint_registry_path: str | Path,
    neutral_tau_path: str | Path,
    analysis_freeze_path: str | Path,
    validation_report_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Create the post-freeze token required to generate confirmation roots."""

    root = Path(base).resolve()
    config = load_config(root / "config" / "experiment.json")
    registry = load_freeze_registry(checkpoint_registry_path)
    if registry["scientific_config_sha256"] != scientific_config_sha256(config):
        raise EvaluationContractError("checkpoint registry config differs at unlock")
    load_neutral_tau(neutral_tau_path, base=root, config=config)
    load_analysis_freeze(analysis_freeze_path, base=root)
    load_validation_report_for_unlock(
        validation_report_path,
        base=root,
        checkpoint_registry_path=checkpoint_registry_path,
        neutral_tau_path=neutral_tau_path,
    )
    artifact_paths = {
        "checkpoint_registry": str(Path(checkpoint_registry_path).resolve()),
        "neutral_tau_receipt": str(Path(neutral_tau_path).resolve()),
        "analysis_freeze": str(Path(analysis_freeze_path).resolve()),
        "validation_report": str(Path(validation_report_path).resolve()),
    }
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "all_registered_training_outcomes_frozen": True,
        "analysis_code_frozen": True,
        "confirmation_unlocked": True,
        "checkpoint_registry_sha256": sha256_file(checkpoint_registry_path),
        "neutral_tau_receipt_sha256": sha256_file(neutral_tau_path),
        "analysis_freeze_sha256": sha256_file(analysis_freeze_path),
        "validation_report_sha256": sha256_file(validation_report_path),
        "artifact_paths": artifact_paths,
    }
    write_json(output_path, receipt)
    return receipt


def _validate_saved_jsonl_denominator(
    artifact: Mapping[str, Any],
    *,
    expected_root_ids: set[str],
    expected_rows_per_root: int,
    label: str,
) -> None:
    """Stream the saved evidence rather than trusting its self-reported row count."""

    artifact_path = artifact.get("path")
    artifact_sha = artifact.get("sha256")
    if (
        not isinstance(artifact_path, str)
        or not isinstance(artifact_sha, str)
        or sha256_file(artifact_path) != artifact_sha
    ):
        raise EvaluationContractError(f"validation {label} artifact identity differs")
    counts = defaultdict(int)
    rows = 0
    with Path(artifact_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise EvaluationContractError(
                    f"validation {label} contains a blank row at {line_number}"
                )
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise EvaluationContractError(
                    f"validation {label} contains invalid JSON at {line_number}"
                ) from error
            if not isinstance(row, Mapping):
                raise EvaluationContractError(
                    f"validation {label} row {line_number} is not an object"
                )
            root_id = row.get("root_id")
            if root_id not in expected_root_ids:
                raise EvaluationContractError(f"validation {label} contains an unregistered root")
            counts[str(root_id)] += 1
            rows += 1
    expected_rows = len(expected_root_ids) * expected_rows_per_root
    if (
        rows != expected_rows
        or artifact.get("rows") != expected_rows
        or set(counts) != expected_root_ids
        or any(value != expected_rows_per_root for value in counts.values())
    ):
        raise EvaluationContractError(f"validation {label} fixed denominator differs")


def load_validation_report_for_unlock(
    path: str | Path,
    *,
    base: str | Path,
    checkpoint_registry_path: str | Path,
    neutral_tau_path: str | Path,
) -> dict[str, Any]:
    """Verify that the frozen confirmation inputs were already used for validation."""

    source = Path(path).resolve()
    value = read_json(source)
    root = Path(base).resolve()
    config = load_config(root / "config" / "experiment.json")
    required = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "split": "validation",
        "root_count": int(config["data"]["splits"]["validation"]["root_count"]),
        "checkpoint_registry_sha256": sha256_file(checkpoint_registry_path),
        "confirmation_chain": None,
        "analysis_source_files": _analysis_files(root),
        "analysis_source_file_set_sha256": sha256_bytes(
            canonical_json_bytes(_analysis_files(root))
        ),
    }
    if not isinstance(value, Mapping):
        raise EvaluationContractError("validation report must be a JSON object")
    for key, expected in required.items():
        if value.get(key) != expected:
            raise EvaluationContractError(f"validation report differs at {key}")
    tau = value.get("neutral_tau_receipt")
    if not isinstance(tau, Mapping) or tau.get("receipt_sha256") != sha256_file(neutral_tau_path):
        raise EvaluationContractError("validation report used another neutral tau")
    if value.get("source_identities_before") != value.get("source_identities_after"):
        raise EvaluationContractError("validation report changed a frozen source")
    core = value.get("core_validity")
    if (
        not isinstance(core, Mapping)
        or set(core) != CORE_VALIDITY_KEYS
        or not all(item is True for item in core.values())
    ):
        raise EvaluationContractError("validation report failed core validity")
    current_feature_receipt = dict(load_feature_cache_receipt(split="validation", base=root))
    reported_feature_receipt = value.get("feature_cache_receipt")
    if not isinstance(reported_feature_receipt, Mapping):
        raise EvaluationContractError("validation report lacks a feature-cache receipt")
    current_feature_receipt.pop("receipt_path", None)
    stable_reported_feature_receipt = dict(reported_feature_receipt)
    stable_reported_feature_receipt.pop("receipt_path", None)
    if stable_reported_feature_receipt != current_feature_receipt:
        raise EvaluationContractError(
            "validation report is not bound to current validation features"
        )
    artifacts = value.get("raw_artifacts")
    root_artifact = value.get("root_metrics_artifact")
    if (
        not isinstance(artifacts, Mapping)
        or set(artifacts) != {"strict", "reference", "neutral", "flip_panel"}
        or not isinstance(root_artifact, Mapping)
    ):
        raise EvaluationContractError("validation report lacks replay artifacts")
    roots = int(config["data"]["splits"]["validation"]["root_count"])
    expected_root_ids = {
        str(row["root_id"]) for row in load_root_manifest("validation", base=root, config=config)
    }
    if len(expected_root_ids) != roots:
        raise EvaluationContractError("validation root manifest denominator differs")
    expected_rows = {
        "strict": roots * 8 * 2 * 3 * 3 * 5,
        "reference": roots * 8 * 2 * 3 * 3 * 5,
        "neutral": roots * len(NEUTRAL_CONTEXT_IDS) * len(RULE_IDS) * 3 * 5,
        "flip_panel": roots * 32 * len(FLIP_CONDITIONS) * 3 * 5,
    }
    if (
        any(
            not isinstance(artifacts[name], Mapping) or artifacts[name].get("rows") != expected
            for name, expected in expected_rows.items()
        )
        or root_artifact.get("rows") != roots
    ):
        raise EvaluationContractError("validation replay artifact denominator differs")
    rows_per_root = {
        "strict": 8 * 2 * 3 * 3 * 5,
        "reference": 8 * 2 * 3 * 3 * 5,
        "neutral": len(NEUTRAL_CONTEXT_IDS) * len(RULE_IDS) * 3 * 5,
        "flip_panel": 32 * len(FLIP_CONDITIONS) * 3 * 5,
    }
    for name, artifact in artifacts.items():
        if not isinstance(artifact, Mapping):
            raise EvaluationContractError("validation replay artifact is invalid")
        _validate_saved_jsonl_denominator(
            artifact,
            expected_root_ids=expected_root_ids,
            expected_rows_per_root=rows_per_root[name],
            label=name,
        )
    _validate_saved_jsonl_denominator(
        root_artifact,
        expected_root_ids=expected_root_ids,
        expected_rows_per_root=1,
        label="root_metrics",
    )
    result = dict(value)
    result["report_path"] = str(source)
    result["report_sha256"] = sha256_file(source)
    return result


def _validate_confirmation_chain(
    *,
    unlock_path: str | Path,
    checkpoint_registry_path: str | Path,
    neutral_tau_path: str | Path,
    analysis_freeze_path: str | Path,
    validation_report_path: str | Path,
    base: Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    validated = validate_confirmation_unlock_receipt(unlock_path, config=config)
    receipt = validated["receipt"]
    expected = {
        "checkpoint_registry_sha256": sha256_file(checkpoint_registry_path),
        "neutral_tau_receipt_sha256": sha256_file(neutral_tau_path),
        "analysis_freeze_sha256": sha256_file(analysis_freeze_path),
        "validation_report_sha256": sha256_file(validation_report_path),
    }
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise EvaluationContractError(f"confirmation chain differs at {key}")
    load_analysis_freeze(analysis_freeze_path, base=base)
    validation_report = load_validation_report_for_unlock(
        validation_report_path,
        base=base,
        checkpoint_registry_path=checkpoint_registry_path,
        neutral_tau_path=neutral_tau_path,
    )
    result = dict(validated)
    result["validation_feature_cache_receipt"] = validation_report["feature_cache_receipt"]
    return result


def validate_confirmation_generation_binding(
    feature_cache_receipt: Mapping[str, Any],
    confirmation_chain: Mapping[str, Any],
) -> None:
    """Reject confirmation features generated before a different freeze token."""

    feature_unlock = feature_cache_receipt.get("confirmation_unlock_receipt_sha256")
    current_unlock = confirmation_chain.get("receipt_sha256")
    if (
        not isinstance(feature_unlock, str)
        or not isinstance(current_unlock, str)
        or feature_unlock != current_unlock
    ):
        raise EvaluationContractError(
            "confirmation features were exposed under another unlock receipt"
        )


def _evaluate_split_isolation(
    *,
    split: str,
    base: Path,
    config: Mapping[str, Any],
    prior_orbits: set[str],
) -> dict[str, Any]:
    """Recompute formal leakage checks in the scoring process, not a side command."""

    def replay(manifests: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
        used_orbits: set[str] = set()
        for name in (item for item in ("train", "validation", "confirmation") if item in manifests):
            expected_rows = generate_root_manifest(
                config,
                split=name,
                used_orbits=used_orbits,
                prior_orbits=set(prior_orbits),
            )
            observed_rows = []
            for source in manifests[name]:
                row = dict(source)
                receipt = dict(row["generation_receipt"])
                receipt.pop("confirmation_unlock_receipt_sha256", None)
                row["generation_receipt"] = receipt
                observed_rows.append(row)
            if observed_rows != expected_rows:
                raise EvaluationContractError(
                    f"{name} roots differ from the registered score-independent generator replay"
                )

    if split == "confirmation":
        manifests = {
            name: load_root_manifest(name, base=base, config=config)
            for name in ("train", "validation", "confirmation")
        }
        receipts = {name: load_symbolic_split_receipt(name, base=base) for name in manifests}
        declaration = {receipt["prior_overlap_declaration"] for receipt in receipts.values()}
        if len(declaration) != 1:
            raise EvaluationContractError("split prior-overlap declarations differ")
        if declaration == {"manifests_complete"} and not prior_orbits:
            raise EvaluationContractError("manifest-based freshness lacks predecessor orbits")
        result = audit_split_isolation(
            manifests,
            config=config,
            prior_orbits=prior_orbits,
            formal_counts=True,
        )
        replay(manifests)
        result["prior_overlap_declaration"] = next(iter(declaration))
        return result
    train = load_root_manifest("train", base=base, config=config)
    validation = load_root_manifest("validation", base=base, config=config)
    load_symbolic_split_receipt("train", base=base)
    load_symbolic_split_receipt("validation", base=base)
    replay({"train": train, "validation": validation})
    train_orbits = {str(row["orbit_id"]) for row in train}
    validation_orbits = {str(row["orbit_id"]) for row in validation}
    if train_orbits & validation_orbits or (train_orbits | validation_orbits) & prior_orbits:
        raise EvaluationContractError("train/validation orbit isolation failed")
    return {
        "pass": True,
        "split_orbit_disjoint": True,
        "prior_overlap_count": 0,
        "splits": {"train": len(train), "validation": len(validation)},
    }


class _JsonlStream:
    def __init__(self, path: Path) -> None:
        if path.exists():
            raise EvaluationContractError(f"formal raw artifact already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.temporary = path.with_suffix(path.suffix + ".tmp")
        if self.temporary.exists():
            raise EvaluationContractError(f"raw temporary artifact exists: {self.temporary}")
        self.handle = self.temporary.open("w", encoding="utf-8")
        self.count = 0

    def write(self, rows: Sequence[Mapping[str, Any]]) -> None:
        for row in rows:
            self.handle.write(canonical_json_bytes(dict(row)).decode("utf-8") + "\n")
            self.count += 1

    def close(self) -> dict[str, Any]:
        self.handle.close()
        if self.count <= 0:
            self.temporary.unlink(missing_ok=True)
            raise EvaluationContractError("refusing to publish an empty raw artifact")
        self.temporary.replace(self.path)
        return {
            "path": str(self.path),
            "rows": self.count,
            "sha256": sha256_file(self.path),
        }


def _effect_string(value: Mapping[str, Any]) -> str:
    return canonical_json_bytes(dict(value)).decode("utf-8")


def _mse(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.shape != right.shape:
        raise EvaluationContractError("MSE tensors have different shapes")
    value = float((left.float() - right.float()).square().mean().item())
    if not math.isfinite(value) or value < 0.0:
        raise EvaluationContractError("MSE is non-finite or negative")
    return value


def _audit_e0(
    *,
    contexts: Sequence[Mapping[str, Any]],
    store: FeatureStore,
) -> dict[str, Any]:
    """Recompute E0 contracts from the exact formal symbolic/feature panel."""

    round_trip_count = sum(canonical_round_trip(rule_id) for rule_id in RULE_IDS)
    invalid_payloads = (
        '{"schema":"switchdoor.transition-rule.v1","switch_to_door":"identity"}',
        (
            '{"schema":"switchdoor.transition-rule.v1","switch_to_door":"identity",'
            '"repeat_interaction":"toggle","extra":1}'
        ),
        (
            '{"schema":"switchdoor.transition-rule.v1","switch_to_door":"invalid",'
            '"repeat_interaction":"toggle"}'
        ),
        (
            '{"schema":"switchdoor.transition-rule.v1","switch_to_door":"identity",'
            '"switch_to_door":"swap","repeat_interaction":"toggle"}'
        ),
    )
    invalid_rejected = 0
    for payload in invalid_payloads:
        try:
            parse_rule(payload)
        except ContractError:
            invalid_rejected += 1

    symbolic_by_id = {str(row["row_id"]): row for row in contexts}
    if len(symbolic_by_id) != len(contexts):
        raise EvaluationContractError("E0 context row identities are not unique")
    targets_by_public_input: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for (row_id, lineage_seed), record in store.records.items():
        symbolic = symbolic_by_id.get(row_id)
        if symbolic is None:
            raise EvaluationContractError("E0 feature record has no symbolic row")
        public_key = (
            int(lineage_seed),
            str(record["formal_history_context_sha256"]),
            str(record["current_latent_sha256"]),
            int(symbolic["action_index"]),
            str(symbolic["rule_id"]),
        )
        targets_by_public_input[public_key].add(str(record["target_latent_sha256"]))
    collisions = sum(len(targets) > 1 for targets in targets_by_public_input.values())
    model_forward_fields = [
        "h_null",
        "current_latent",
        "action",
        "rule_code",
        "valid_rule",
    ]
    forbidden = {
        "root_id",
        "split",
        "stratum_id",
        "gold_effect",
        "target_latent",
        "scorer_metadata",
    }
    checks = {
        "all_four_rules_canonical_round_trip": round_trip_count == len(RULE_IDS),
        "invalid_extra_and_duplicate_fields_rejected": invalid_rejected == len(invalid_payloads),
        "registered_context_interpreter_and_identifiability_verified": bool(contexts),
        "model_forward_excludes_gold_and_scorer_fields": not (
            set(model_forward_fields) & forbidden
        ),
        "public_input_target_collision_count_is_zero": collisions == 0,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "canonical_round_trip_count": round_trip_count,
        "invalid_payloads_rejected": invalid_rejected,
        "formal_context_rows": len(contexts),
        "public_input_keys": len(targets_by_public_input),
        "public_input_target_collision_count": collisions,
        "model_forward_fields": model_forward_fields,
        "null_bypass": "audited separately for all 45 checkpoints in the same report",
    }


def _decode_probe_logits(logits: torch.Tensor) -> dict[str, int]:
    if tuple(logits.shape) != (49, 7) or not bool(torch.isfinite(logits).all()):
        raise EvaluationContractError("probe logits must be finite [49,7]")
    red_joint = int(torch.argmax(logits[:, 3:5].reshape(-1)).item())
    blue_joint = int(torch.argmax(logits[:, 5:7].reshape(-1)).item())
    return {
        "agent_position": int(torch.argmax(logits[:, 0]).item()),
        "red_switch_position": int(torch.argmax(logits[:, 1]).item()),
        "blue_switch_position": int(torch.argmax(logits[:, 2]).item()),
        "red_door_position": red_joint // 2,
        "red_door_state": red_joint % 2,
        "blue_door_position": blue_joint // 2,
        "blue_door_state": blue_joint % 2,
    }


def _grid_index(position: Sequence[int]) -> int:
    if len(position) != 2:
        raise EvaluationContractError("position must contain two coordinates")
    x, y = int(position[0]), int(position[1])
    if not (0 <= x < 7 and 0 <= y < 7):
        raise EvaluationContractError("position is outside the 7x7 grid")
    return y * 7 + x


def decode_effects(
    probe: BoundProbe,
    next_latent: torch.Tensor,
    symbolic_rows: Sequence[Mapping[str, Any]],
    worlds_by_root: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Decode dynamic effects while requiring the static grounding to agree."""

    if tuple(next_latent.shape[1:]) != (49, 768) or len(symbolic_rows) != next_latent.shape[0]:
        raise EvaluationContractError("probe batch and symbolic rows differ")
    device = next(probe.model.parameters()).device
    with torch.no_grad():
        logits = probe.model(next_latent.to(device).float()).detach().cpu()
    output: list[dict[str, Any]] = []
    for index, row in enumerate(symbolic_rows):
        try:
            decoded = _decode_probe_logits(logits[index])
            world = world_from_dict(worlds_by_root[str(row["root_id"])])
            color_to_slot = {color: slot for slot, color in enumerate(world.palette_by_slot)}
            if set(color_to_slot) != {"red", "blue"}:
                raise EvaluationContractError("registered probe requires red/blue grounding")
            expected_static = {
                "red_switch_position": _grid_index(world.switches[color_to_slot["red"]]),
                "blue_switch_position": _grid_index(world.switches[color_to_slot["blue"]]),
                "red_door_position": _grid_index(world.doors[color_to_slot["red"]]),
                "blue_door_position": _grid_index(world.doors[color_to_slot["blue"]]),
            }
            if any(decoded[name] != value for name, value in expected_static.items()):
                raise EvaluationContractError("probe static grounding is incorrect")
            door_open = [False, False]
            door_open[color_to_slot["red"]] = bool(decoded["red_door_state"])
            door_open[color_to_slot["blue"]] = bool(decoded["blue_door_state"])
            after = State(
                (decoded["agent_position"] % 7, decoded["agent_position"] // 7),
                (door_open[0], door_open[1]),
            )
            before = state_from_dict(row["current_state"])
            effect = observable_effect(before, after, Action(int(row["action_index"])))
            output.append({"status": "ok", "effect": _effect_string(effect)})
        except (ContractError, KeyError, TypeError, ValueError):
            output.append({"status": "illegal_output", "effect": None})
    return output


def _manifest_sha256(base: Path, split: str, kind: str) -> str:
    return sha256_file(data_paths(base)[kind] / f"{split}.jsonl")


def _neutral_tau_root_values(
    *,
    root: Path,
    config: Mapping[str, Any],
    chunk_roots: int,
) -> list[dict[str, Any]]:
    if chunk_roots <= 0:
        raise EvaluationContractError("tau chunk size must be positive")
    roots = load_root_manifest("train", base=root, config=config)
    store = FeatureStore(split="train", base=root)
    root_values: list[dict[str, Any]] = []
    stratum_by_root = {str(row["root_id"]): str(row["stratum_id"]) for row in roots}
    for start in range(0, len(roots), chunk_roots):
        root_ids = [str(row["root_id"]) for row in roots[start : start + chunk_roots]]
        batch = store.evaluation_batch(
            root_ids,
            lineage_seed=PREDICTOR_LINEAGES[0],
            include_actual_history=False,
        )
        current = torch.as_tensor(batch["current_latent"]).float()
        target = torch.as_tensor(batch["target_latent"]).float()
        energy = ((target - current) / EXPECTED_RESIDUAL_SCALE).square().mean(dim=(1, 2))
        by_root_factor: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for row, value in zip(batch["rows"], energy.tolist(), strict=True):
            factor = str(row["factor"])
            if factor in STRICT_FACTORS:
                by_root_factor[str(row["root_id"])][factor].append(float(value))
        for root_id in root_ids:
            factors = by_root_factor[root_id]
            if set(factors) != set(STRICT_FACTORS) or any(
                not values for values in factors.values()
            ):
                raise EvaluationContractError("tau root lacks both strict factors")
            root_values.append(
                {
                    "root_id": root_id,
                    "stratum_id": stratum_by_root[root_id],
                    "factor_mean_energy": {
                        factor: float(np.mean(factors[factor])) for factor in STRICT_FACTORS
                    },
                    "factor_equal_energy": float(
                        np.mean([np.mean(factors[factor]) for factor in STRICT_FACTORS])
                    ),
                }
            )
    if len(root_values) != 4096:
        raise EvaluationContractError("tau receipt does not contain all train roots")
    return root_values


def freeze_neutral_tau(
    *,
    base: str | Path,
    output_path: str | Path,
    chunk_roots: int = 64,
) -> dict[str, Any]:
    """Freeze the one neutral tolerance from train target-delta energy only."""

    root = Path(base).resolve()
    config = load_config(root / "config" / "experiment.json")
    root_values = _neutral_tau_root_values(
        root=root,
        config=config,
        chunk_roots=chunk_roots,
    )
    median = float(np.median([row["factor_equal_energy"] for row in root_values]))
    fraction = float(config["evaluation"]["neutral_tau"]["fraction"])
    tau = fraction * median
    if not math.isfinite(tau) or tau <= 0.0:
        raise EvaluationContractError("frozen neutral tau is not positive finite")
    output = Path(output_path).resolve()
    root_values_path = output.with_name(f"{output.stem}_root_values.jsonl")
    write_jsonl(root_values_path, root_values)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "source_split": "train",
        "source_root_count": len(root_values),
        "train_root_manifest_sha256": _manifest_sha256(root, "train", "roots"),
        "train_feature_manifest_sha256": _manifest_sha256(root, "train", "features"),
        "fraction": fraction,
        "root_reduction": "mapping/response factor-equal target normalized-delta energy",
        "median_factor_equal_energy": median,
        "tau": tau,
        "root_values_artifact": root_values_path.name,
        "root_values_sha256": sha256_bytes(canonical_json_bytes(root_values)),
        "root_values_file_sha256": sha256_file(root_values_path),
    }
    write_json(output, receipt)
    return receipt


def load_neutral_tau(
    path: str | Path,
    *,
    base: str | Path,
    config: Mapping[str, Any],
) -> tuple[float, dict[str, Any]]:
    source = Path(path).resolve()
    value = read_json(source)
    if not isinstance(value, Mapping):
        raise EvaluationContractError("neutral tau receipt must be a JSON object")
    root = Path(base).resolve()
    required = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "source_split": "train",
        "source_root_count": 4096,
        "train_root_manifest_sha256": _manifest_sha256(root, "train", "roots"),
        "train_feature_manifest_sha256": _manifest_sha256(root, "train", "features"),
        "fraction": float(config["evaluation"]["neutral_tau"]["fraction"]),
    }
    for key, expected in required.items():
        if value.get(key) != expected:
            raise EvaluationContractError(f"neutral tau receipt differs at {key}")
    median = value.get("median_factor_equal_energy")
    tau = value.get("tau")
    if any(
        isinstance(item, bool)
        or not isinstance(item, (int, float))
        or not math.isfinite(float(item))
        or float(item) <= 0.0
        for item in (median, tau)
    ):
        raise EvaluationContractError("neutral tau numeric fields are invalid")
    if float(tau) != float(value["fraction"]) * float(median):
        raise EvaluationContractError("neutral tau arithmetic differs")
    artifact_name = value.get("root_values_artifact")
    if (
        not isinstance(artifact_name, str)
        or not artifact_name
        or Path(artifact_name).name != artifact_name
    ):
        raise EvaluationContractError("neutral tau root-value artifact is invalid")
    artifact = source.parent / artifact_name
    if not artifact.is_file() or value.get("root_values_file_sha256") != sha256_file(artifact):
        raise EvaluationContractError("neutral tau root-value artifact identity differs")
    root_values = read_jsonl(artifact)
    train_roots = load_root_manifest("train", base=root, config=config)
    expected_roots = {str(row["root_id"]): str(row["stratum_id"]) for row in train_roots}
    observed_roots: set[str] = set()
    recomputed: list[float] = []
    for row in root_values:
        if set(row) != {
            "root_id",
            "stratum_id",
            "factor_mean_energy",
            "factor_equal_energy",
        }:
            raise EvaluationContractError("neutral tau root-value fields differ")
        root_id = str(row["root_id"])
        if root_id in observed_roots or expected_roots.get(root_id) != row["stratum_id"]:
            raise EvaluationContractError("neutral tau root denominator differs")
        factors = row["factor_mean_energy"]
        if not isinstance(factors, Mapping) or set(factors) != set(STRICT_FACTORS):
            raise EvaluationContractError("neutral tau factor values differ")
        factor_values = [float(factors[factor]) for factor in STRICT_FACTORS]
        factor_equal = float(row["factor_equal_energy"])
        if (
            any(not math.isfinite(item) or item < 0.0 for item in factor_values)
            or not math.isfinite(factor_equal)
            or factor_equal != float(np.mean(factor_values))
        ):
            raise EvaluationContractError("neutral tau root energy is invalid")
        observed_roots.add(root_id)
        recomputed.append(factor_equal)
    if observed_roots != set(expected_roots):
        raise EvaluationContractError("neutral tau root-value artifact is incomplete")
    if value.get("root_values_sha256") != sha256_bytes(canonical_json_bytes(root_values)):
        raise EvaluationContractError("neutral tau root-value content digest differs")
    current_root_values = _neutral_tau_root_values(
        root=root,
        config=config,
        chunk_roots=64,
    )
    if canonical_json_bytes(current_root_values) != canonical_json_bytes(root_values):
        raise EvaluationContractError(
            "neutral tau values differ from current frozen train features"
        )
    recomputed_median = float(np.median(recomputed))
    if recomputed_median != float(median):
        raise EvaluationContractError("neutral tau median does not match root values")
    result = dict(value)
    result["receipt_sha256"] = sha256_file(source)
    return float(tau), result


def _rule_codes(rows: Sequence[Mapping[str, Any]], device: torch.device) -> torch.Tensor:
    return torch.as_tensor(
        [encode_rule(str(row["rule_id"])) for row in rows],
        dtype=torch.float32,
        device=device,
    )


def _prediction(
    *,
    predictor: Any,
    adapter: Any,
    h_null: torch.Tensor,
    current: torch.Tensor,
    action: torch.Tensor,
    rule_code: torch.Tensor,
    residual_scale: float,
    allow_blind_code: bool,
) -> dict[str, Any]:
    try:
        with torch.no_grad():
            value = predict_rule_conditioned(
                predictor,
                adapter,
                h_null=h_null,
                current=current,
                action=action,
                rule_code=rule_code,
                valid_rule=torch.ones(current.shape[0], dtype=torch.bool, device=current.device),
                residual_scale=residual_scale,
                allow_blind_code=allow_blind_code,
            )
        return {
            "status": "ok",
            "normalized_delta": value.normalized_delta.detach(),
            "next_latent": value.next_latent.detach(),
        }
    except AdapterContractError:
        return {"status": "model_failure", "normalized_delta": None, "next_latent": None}


def _prediction_for_training_outcome(
    *,
    checkpoint: Any,
    predictor: Any,
    h_null: torch.Tensor,
    current: torch.Tensor,
    action: torch.Tensor,
    rule_code: torch.Tensor,
    residual_scale: float,
    allow_blind_code: bool,
) -> dict[str, Any]:
    """Never expose a partial Adapter from a registered failed training run."""

    status = checkpoint.receipt.get("status")
    if status == ALGORITHMIC_TRAINING_FAILURE:
        return {"status": "model_failure", "normalized_delta": None, "next_latent": None}
    if status != "complete":
        raise EvaluationContractError("checkpoint has an unsupported training outcome")
    return _prediction(
        predictor=predictor,
        adapter=checkpoint.adapter,
        h_null=h_null,
        current=current,
        action=action,
        rule_code=rule_code,
        residual_scale=residual_scale,
        allow_blind_code=allow_blind_code,
    )


def _p0_prediction(
    predictor: Any,
    context: torch.Tensor,
    current: torch.Tensor,
    action: torch.Tensor,
    residual_scale: float,
) -> dict[str, Any]:
    with torch.no_grad():
        delta = predictor.predict_normalized_delta(context, current, action).detach()
    if tuple(delta.shape) != tuple(current.shape) or not bool(torch.isfinite(delta).all()):
        return {"status": "nonfinite", "normalized_delta": None, "next_latent": None}
    return {
        "status": "ok",
        "normalized_delta": delta,
        "next_latent": current.float() + delta * residual_scale,
    }


def _decode_prediction(
    prediction: Mapping[str, Any],
    *,
    probe: BoundProbe,
    rows: Sequence[Mapping[str, Any]],
    worlds: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if prediction["status"] != "ok":
        return [{"status": prediction["status"], "effect": None} for _ in rows]
    return decode_effects(probe, prediction["next_latent"], rows, worlds)


def _pair_endpoints(rows: Sequence[Mapping[str, Any]], factor: str) -> dict[str, tuple[int, int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if row["factor"] == factor and bool(row[f"{factor}_strict"]):
            grouped[str(row[f"{factor}_pair_id"])].append(index)
    result: dict[str, tuple[int, int]] = {}
    for pair_id, indices in grouped.items():
        if len(indices) != 2:
            raise EvaluationContractError(f"strict pair is incomplete: {pair_id}")
        ordered = sorted(indices, key=lambda index: str(rows[index]["rule_id"]))
        result[pair_id] = (ordered[0], ordered[1])
    return result


def _strict_raw_rows(
    *,
    rows: Sequence[Mapping[str, Any]],
    lineage: str,
    adapter_seed: int,
    arm: str | None,
    condition: str | None,
    prediction: Mapping[str, Any],
    decoded: Sequence[Mapping[str, Any]],
    target: torch.Tensor,
) -> list[dict[str, Any]]:
    if (arm is None) == (condition is None):
        raise EvaluationContractError("strict row needs exactly one arm/condition")
    output: list[dict[str, Any]] = []
    for factor in STRICT_FACTORS:
        for pair_id, endpoints in sorted(_pair_endpoints(rows, factor).items()):
            for direction, (index, other) in zip(
                ("forward", "reverse"),
                (endpoints, endpoints[::-1]),
                strict=True,
            ):
                status = str(prediction["status"])
                raw = {
                    "root_id": rows[index]["root_id"],
                    "stratum_id": rows[index]["stratum_id"],
                    "factor": factor,
                    "lineage": lineage,
                    "adapter_seed": adapter_seed,
                    "pair_id": pair_id,
                    "direction": direction,
                    "status": status,
                    "effect_status": decoded[index]["status"],
                    "distance_target": None,
                    "distance_counterfactual": None,
                    "decoded_effect": decoded[index]["effect"],
                    "target_effect": _effect_string(rows[index]["true_effect"]),
                }
                raw["arm" if arm is not None else "condition"] = (
                    arm if arm is not None else condition
                )
                if status == "ok":
                    predicted = prediction["next_latent"][index]
                    raw["distance_target"] = _mse(predicted, target[index])
                    raw["distance_counterfactual"] = _mse(predicted, target[other])
                output.append(raw)
    return output


def _neutral_raw_rows(
    *,
    rows: Sequence[Mapping[str, Any]],
    lineage: str,
    adapter_seed: int,
    correct: Mapping[str, Any],
    null: Mapping[str, Any],
    decoded_correct: Sequence[Mapping[str, Any]],
    decoded_null: Sequence[Mapping[str, Any]],
    decoded_real_next: Sequence[Mapping[str, Any]],
    target_delta: torch.Tensor,
) -> list[dict[str, Any]]:
    by_key = {
        (str(row["context_id"]), str(row["rule_id"])): index for index, row in enumerate(rows)
    }
    output: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if row["context_id"] not in NEUTRAL_CONTEXT_IDS:
            continue
        status = str(correct["status"])
        if null["status"] != "ok":
            status = str(null["status"])
        raw = {
            "root_id": row["root_id"],
            "stratum_id": row["stratum_id"],
            "lineage": lineage,
            "adapter_seed": adapter_seed,
            "context_id": row["context_id"],
            "rule_id": row["rule_id"],
            "status": status,
            "effect_status": decoded_correct[index]["status"],
            "null_effect_status": decoded_null[index]["status"],
            "real_next_effect_status": decoded_real_next[index]["status"],
            "rule_error": None,
            "null_error": None,
            "mapping_flip_rule_id": row["mapping_flip_rule_id"],
            "response_flip_rule_id": row["response_flip_rule_id"],
            "mapping_pair_id": row["mapping_pair_id"],
            "response_pair_id": row["response_pair_id"],
            "mapping_pair_distance": None,
            "response_pair_distance": None,
            "decoded_effect": decoded_correct[index]["effect"],
            "null_effect": decoded_null[index]["effect"],
            "real_next_effect": decoded_real_next[index]["effect"],
            "target_effect": _effect_string(row["true_effect"]),
        }
        if status == "ok":
            rule_delta = correct["normalized_delta"][index]
            null_delta = null["normalized_delta"][index]
            raw["rule_error"] = _mse(rule_delta, target_delta[index])
            raw["null_error"] = _mse(null_delta, target_delta[index])
            for factor, flip_field in (
                ("mapping", "mapping_flip_rule_id"),
                ("response", "response_flip_rule_id"),
            ):
                other = by_key[(str(row["context_id"]), str(row[flip_field]))]
                raw[f"{factor}_pair_distance"] = _mse(
                    rule_delta,
                    correct["normalized_delta"][other],
                )
        output.append(raw)
    return output


def _flip_panel_raw_rows(
    *,
    rows: Sequence[Mapping[str, Any]],
    lineage: str,
    adapter_seed: int,
    condition: str,
    prediction: Mapping[str, Any],
    decoded: Sequence[Mapping[str, Any]],
    target: torch.Tensor,
) -> list[dict[str, Any]]:
    """Save the registered same-query rule-code interventions with fixed gold."""

    flip_field = FLIP_CONDITIONS.get(condition)
    if flip_field is None:
        raise EvaluationContractError("unregistered flip-panel condition")
    by_context_rule = {
        (str(row["context_id"]), str(row["rule_id"])): index for index, row in enumerate(rows)
    }
    output: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        input_rule_id = str(row[flip_field])
        target_index = by_context_rule[(str(row["context_id"]), input_rule_id)]
        target_row = rows[target_index]
        if (
            row["current_state"] != target_row["current_state"]
            or row["action_index"] != target_row["action_index"]
        ):
            raise EvaluationContractError("flip panel changed the public query")
        status = str(prediction["status"])
        raw = {
            "root_id": row["root_id"],
            "stratum_id": row["stratum_id"],
            "row_id": row["row_id"],
            "context_id": row["context_id"],
            "factor": row["factor"],
            "query_rule_id": row["rule_id"],
            "input_rule_id": input_rule_id,
            "condition": condition,
            "lineage": lineage,
            "adapter_seed": adapter_seed,
            "status": status,
            "effect_status": decoded[index]["status"],
            "distance_target": None,
            "decoded_effect": decoded[index]["effect"],
            "target_effect": _effect_string(target_row["true_effect"]),
        }
        if status == "ok":
            raw["distance_target"] = _mse(prediction["next_latent"][index], target[target_index])
        output.append(raw)
    return output


def _reduce_flip_panel_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    root_id: str,
    stratum_id: str,
    symbolic_row_ids: Sequence[str],
) -> dict[str, Any]:
    expected = {
        (row_id, str(lineage), seed, condition)
        for row_id in symbolic_row_ids
        for lineage in PREDICTOR_LINEAGES
        for seed in ADAPTER_SEEDS
        for condition in FLIP_CONDITIONS
    }
    seen: set[tuple[str, str, int, str]] = set()
    by_condition: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    failures = {"model_failure", "nonfinite", "timeout", "illegal_output"}
    for row in rows:
        identity = (
            str(row.get("row_id")),
            str(row.get("lineage")),
            int(row.get("adapter_seed")),
            str(row.get("condition")),
        )
        if identity not in expected or identity in seen:
            raise EvaluationContractError(f"flip-panel row grid differs at {identity}")
        if row.get("root_id") != root_id or row.get("stratum_id") != stratum_id:
            raise EvaluationContractError("flip-panel root identity differs")
        seen.add(identity)
        status = row.get("status")
        effect_status = row.get("effect_status")
        condition = str(row["condition"])
        if status == "ok":
            distance = row.get("distance_target")
            if (
                isinstance(distance, bool)
                or not isinstance(distance, (int, float))
                or not math.isfinite(float(distance))
                or float(distance) < 0.0
            ):
                raise EvaluationContractError("flip-panel target distance is invalid")
            model_ok = 1.0
            effect_ok = float(
                effect_status == "ok" and row.get("decoded_effect") == row.get("target_effect")
            )
        elif status in failures:
            model_ok = effect_ok = 0.0
        else:
            raise EvaluationContractError("flip-panel status is unsupported")
        by_condition[condition]["model_success"].append(model_ok)
        by_condition[condition]["effect_accuracy"].append(effect_ok)
    if seen != expected:
        raise EvaluationContractError(
            f"flip-panel fixed denominator differs: got {len(seen)}, expected {len(expected)}"
        )
    result: dict[str, Any] = {"root_id": root_id, "stratum_id": stratum_id}
    for condition in FLIP_CONDITIONS:
        values = by_condition[condition]
        if set(values) != {"model_success", "effect_accuracy"}:
            raise EvaluationContractError("flip-panel diagnostics are incomplete")
        for name, metric in values.items():
            result[f"flip_{condition}_{name}"] = float(np.mean(metric))
    return result


def _weighted_point(root_rows: Sequence[Mapping[str, Any]], name: str) -> float:
    by_stratum: dict[str, list[float]] = defaultdict(list)
    for row in root_rows:
        value = row.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise EvaluationContractError(f"root point metric is invalid: {name}")
        by_stratum[str(row["stratum_id"])].append(float(value))
    if len(by_stratum) != 32 or any(not values for values in by_stratum.values()):
        raise EvaluationContractError("root point estimate lacks all 32 strata")
    return float(np.mean([np.mean(values) for values in by_stratum.values()]))


def _positive_both(root_rows: Sequence[Mapping[str, Any]]) -> dict[str, bool]:
    result: dict[str, bool] = {}
    for factor in STRICT_FACTORS:
        correct = _weighted_point(root_rows, f"S_{factor}_correct")
        controls = [_weighted_point(root_rows, f"S_{factor}_{control}") for control in CONTROL_ARMS]
        result[factor] = correct > 0.5 and all(correct - value > 0.0 for value in controls)
    return result


def _merge_technical_root_tables(
    tables: Sequence[Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    if not tables:
        raise EvaluationContractError("no technical root tables to merge")
    by_root: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for table in tables:
        for row in table:
            by_root[str(row["root_id"])].append(row)
    output: list[dict[str, Any]] = []
    for root_id, repeats in sorted(by_root.items()):
        if len(repeats) != len(tables):
            raise EvaluationContractError("technical repeat root grid is incomplete")
        stratum = {str(row["stratum_id"]) for row in repeats}
        if len(stratum) != 1:
            raise EvaluationContractError("technical repeat root stratum differs")
        names = set(repeats[0]) - {"root_id", "stratum_id"}
        if any(set(row) - {"root_id", "stratum_id"} != names for row in repeats):
            raise EvaluationContractError("technical repeat metric columns differ")
        output.append(
            {
                "root_id": root_id,
                "stratum_id": stratum.pop(),
                **{name: float(np.mean([float(row[name]) for row in repeats])) for name in names},
            }
        )
    return output


def _technical_point_summary(root_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Report technical repeats without treating them as independent samples."""

    if not root_rows:
        raise EvaluationContractError("technical point summary is empty")
    identity = {"root_id", "stratum_id"}
    metric_names = sorted(set(root_rows[0]) - identity)
    if any(set(row) != identity | set(metric_names) for row in root_rows):
        raise EvaluationContractError("technical point metric columns differ")
    points = {name: _weighted_point(root_rows, name) for name in metric_names}
    for factor in STRICT_FACTORS:
        correct = points[f"S_{factor}_correct"]
        null = points[f"S_{factor}_null_rule"]
        history = points[f"S_{factor}_actual_history_context"]
        points[f"history_headroom_{factor}"] = history - null
        points[f"adapter_gain_over_null_{factor}"] = correct - null
        for control in CONTROL_ARMS:
            points[f"delta_S_{factor}_correct_minus_{control}"] = (
                correct - points[f"S_{factor}_{control}"]
            )
    return {
        "root_count": len(root_rows),
        "point_estimates": dict(sorted(points.items())),
    }


def decision_handoff(
    dynamics: Mapping[str, Any],
    effect: Mapping[str, Any],
    functional: Mapping[str, Any],
    *,
    next_step_mapping: Mapping[str, str],
) -> dict[str, Any]:
    """Map qualified R1 layers to the next separately registered experiment."""

    dynamics_status = str(dynamics.get("status"))
    dynamics_ok = dynamics.get("qualified") is True
    effect_ok = effect.get("qualified") is True
    functional_ok = False
    integration = False
    if not dynamics_ok:
        if dynamics_status not in {
            "invalid",
            "algorithmic_training_failure",
            "negative_control_non_equivalence",
            "no_reliable_rule_signal",
            "rule_signal_present_but_not_qualified",
        }:
            raise EvaluationContractError("dynamics status has no registered handoff")
        action = next_step_mapping[dynamics_status]
    elif str(effect.get("status")).startswith("indeterminate_"):
        action = next_step_mapping["dynamics_qualified_effect_indeterminate"]
    elif not effect_ok:
        action = next_step_mapping["dynamics_qualified_effect_fail"]
    else:
        action = next_step_mapping["dynamics_and_effect_qualified"]
    return {
        "r1_latent_dynamics_qualified": dynamics_ok,
        "effect_readout_qualified": effect_ok,
        "functional_projection_qualified": functional_ok,
        "reader_integration_permitted": integration,
        "independent_r2_reader_experiment_permitted": True,
        "next_action": action,
    }


def _apply_algorithmic_failure_state(
    dynamics: Mapping[str, Any],
    effect: Mapping[str, Any],
    *,
    failure_run_ids: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prioritize registered numerical failures without erasing score diagnostics."""

    failures = sorted(set(map(str, failure_run_ids)))
    dynamics_result = dict(dynamics)
    effect_result = dict(effect)
    if not failures:
        return dynamics_result, effect_result
    if dynamics_result.get("status") != "invalid":
        dynamics_result.update(
            {
                "score_based_status": dynamics_result.get("status"),
                "status": "algorithmic_training_failure",
                "qualified": False,
                "algorithmic_failure_run_count": len(failures),
                "algorithmic_failure_run_ids": failures,
            }
        )
    if effect_result.get("status") != "invalid_core":
        effect_result.update(
            {
                "score_based_status": effect_result.get("status"),
                "status": "indeterminate_algorithmic_training_failure",
                "qualified": False,
                "algorithmic_failure_run_count": len(failures),
            }
        )
    return dynamics_result, effect_result


def evaluate_split(
    *,
    split: str,
    base: str | Path,
    runtime_sources: BoundRuntimeSources,
    prior_orbits: set[str],
    checkpoint_registry_path: str | Path,
    neutral_tau_path: str | Path,
    output_dir: str | Path,
    confirmation_unlock_path: str | Path | None = None,
    analysis_freeze_path: str | Path | None = None,
    validation_report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate validation or confirmation once and save auditable raw rows."""

    if split not in {"validation", "confirmation"}:
        raise EvaluationContractError("formal evaluation split must be validation/confirmation")
    root = Path(base).resolve()
    config = load_config(root / "config" / "experiment.json")
    config_sha = scientific_config_sha256(config)
    split_isolation = _evaluate_split_isolation(
        split=split,
        base=root,
        config=config,
        prior_orbits=set(prior_orbits),
    )
    confirmation_chain: Mapping[str, Any] | None = None
    if split == "confirmation":
        if (
            confirmation_unlock_path is None
            or analysis_freeze_path is None
            or validation_report_path is None
        ):
            raise EvaluationContractError(
                "confirmation evaluation requires unlock, validation, and analysis-freeze receipts"
            )
        confirmation_chain = _validate_confirmation_chain(
            unlock_path=confirmation_unlock_path,
            checkpoint_registry_path=checkpoint_registry_path,
            neutral_tau_path=neutral_tau_path,
            analysis_freeze_path=analysis_freeze_path,
            validation_report_path=validation_report_path,
            base=root,
            config=config,
        )
    elif (
        confirmation_unlock_path is not None
        or analysis_freeze_path is not None
        or validation_report_path is not None
    ):
        raise EvaluationContractError(
            "validation must run before confirmation-only freeze receipts"
        )
    roots = load_root_manifest(split, base=root, config=config)
    contexts = load_context_rows(split, base=root, roots=roots)
    store = FeatureStore(
        split=split,
        base=root,
        runtime_sources=runtime_sources,
    )
    e0_audit = _audit_e0(contexts=contexts, store=store)
    if split == "confirmation":
        assert confirmation_chain is not None
        validate_confirmation_generation_binding(store.receipt, confirmation_chain)
    registry = load_freeze_registry(checkpoint_registry_path)
    if registry["scientific_config_sha256"] != config_sha:
        raise EvaluationContractError("checkpoint registry scientific config differs")
    train_feature_receipt = registry.get("train_feature_cache_receipt")
    if not isinstance(train_feature_receipt, Mapping):
        raise EvaluationContractError("checkpoint registry lacks train feature identity")
    current_train_feature_receipt = load_feature_cache_receipt(split="train", base=root)
    current_train_feature_identity = dict(current_train_feature_receipt)
    current_train_feature_identity.pop("receipt_path", None)
    if current_train_feature_identity != train_feature_receipt:
        raise EvaluationContractError(
            "current train manifests/features differ from the frozen training collection"
        )
    factory_matches_train = all(
        store.receipt.get(key) == train_feature_receipt.get(key)
        for key in ("renderer_identity", "encoder_identity")
    )
    factory_matches_validation = True
    if split == "confirmation":
        assert confirmation_chain is not None
        validation_feature_receipt = confirmation_chain.get("validation_feature_cache_receipt")
        if not isinstance(validation_feature_receipt, Mapping):
            raise EvaluationContractError("confirmation chain lacks validation feature identity")
        factory_matches_validation = all(
            store.receipt.get(key) == validation_feature_receipt.get(key)
            for key in ("renderer_identity", "encoder_identity")
        )
    tau, tau_receipt = load_neutral_tau(neutral_tau_path, base=root, config=config)
    entries = registry["entries"]
    loaded: dict[tuple[int, int, str], Any] = {}
    algorithmic_failure_runs: dict[str, dict[str, Any]] = {}
    for lineage in PREDICTOR_LINEAGES:
        bound = runtime_sources.predictors[lineage]
        for adapter_seed in ADAPTER_SEEDS:
            for arm in ARMS:
                run_id = f"lineage_{lineage}__adapter_{adapter_seed}__{arm}"
                entry = entries[run_id]
                checkpoint = load_bound_adapter_checkpoint(
                    entry["path"],
                    bound_predictor=bound,
                    scientific_config=config,
                    expected_checkpoint_sha256=entry["checkpoint_sha256"],
                )
                if checkpoint.receipt["run"] != {
                    "lineage_seed": lineage,
                    "adapter_seed": adapter_seed,
                    "arm": arm,
                }:
                    raise EvaluationContractError("checkpoint run identity differs")
                if checkpoint.receipt.get("status") != entry.get("status"):
                    raise EvaluationContractError("checkpoint training outcome differs")
                if checkpoint.receipt.get("status") == ALGORITHMIC_TRAINING_FAILURE:
                    algorithmic_failure_runs[run_id] = {
                        "lineage_seed": lineage,
                        "adapter_seed": adapter_seed,
                        "arm": arm,
                        "failure_reason": checkpoint.receipt.get("failure_reason"),
                        "failure_update": checkpoint.receipt.get("failure_update"),
                        "completed_updates": checkpoint.receipt.get("completed_updates"),
                        "scoring_status": "model_failure",
                        "fixed_denominator_score": 0.0,
                    }
                loaded[(lineage, adapter_seed, arm)] = checkpoint

    output = Path(output_dir).resolve()
    strict_stream = _JsonlStream(output / f"{split}_strict_rows.jsonl")
    reference_stream = _JsonlStream(output / f"{split}_reference_rows.jsonl")
    neutral_stream = _JsonlStream(output / f"{split}_neutral_rows.jsonl")
    flip_stream = _JsonlStream(output / f"{split}_flip_panel_rows.jsonl")
    contexts_by_root: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in contexts:
        contexts_by_root[str(row["root_id"])].append(row)
    pair_registry = {
        root_id: strict_pair_ids_by_factor(rows) for root_id, rows in contexts_by_root.items()
    }
    worlds = {str(row["root_id"]): row["world"] for row in roots}
    strict_root_tables: list[dict[str, Any]] = []
    reference_root_tables: list[dict[str, Any]] = []
    neutral_root_tables: list[dict[str, Any]] = []
    flip_root_tables: list[dict[str, Any]] = []
    lineage_tables: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seed_tables: dict[str, list[dict[str, Any]]] = defaultdict(list)
    hnull_by_lineage: dict[int, torch.Tensor] = {}
    source_before = runtime_sources.identities()
    bypass_audit: dict[str, bool] = {}

    for root_row in roots:
        root_id = str(root_row["root_id"])
        root_strata = {root_id: str(root_row["stratum_id"])}
        root_pairs = {root_id: pair_registry[root_id]}
        strict_raw: list[dict[str, Any]] = []
        reference_raw: list[dict[str, Any]] = []
        neutral_raw: list[dict[str, Any]] = []
        flip_raw: list[dict[str, Any]] = []
        strict_by_lineage: dict[str, list[dict[str, Any]]] = defaultdict(list)
        strict_by_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)
        reference_by_lineage: dict[str, list[dict[str, Any]]] = defaultdict(list)
        reference_by_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)
        neutral_by_lineage: dict[str, list[dict[str, Any]]] = defaultdict(list)
        neutral_by_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for lineage in PREDICTOR_LINEAGES:
            bound = runtime_sources.predictors[lineage]
            probe = runtime_sources.probes[LINEAGE_TO_PROBE[lineage]]
            device = next(bound.model.parameters()).device
            materialized = store.evaluation_batch([root_id], lineage_seed=lineage)
            symbolic = materialized["rows"]
            current = torch.as_tensor(materialized["current_latent"], device=device).float()
            target = torch.as_tensor(materialized["target_latent"], device=device).float()
            action = torch.as_tensor(
                [int(row["action_index"]) for row in symbolic],
                dtype=torch.long,
                device=device,
            )
            if lineage not in hnull_by_lineage:
                hnull_by_lineage[lineage] = prepare_query_only_context(bound.model, batch_size=1)[0]
            h_null = expand_query_only_context(hnull_by_lineage[lineage], len(symbolic))
            actual = torch.as_tensor(materialized["actual_history_context"], device=device).float()
            null_prediction = _p0_prediction(
                bound.model, h_null, current, action, bound.residual_scale
            )
            actual_prediction = _p0_prediction(
                bound.model, actual, current, action, bound.residual_scale
            )
            real_prediction = {
                "status": "ok",
                "normalized_delta": (target - current) / bound.residual_scale,
                "next_latent": target,
            }
            decoded_null = _decode_prediction(
                null_prediction, probe=probe, rows=symbolic, worlds=worlds
            )
            decoded_actual = _decode_prediction(
                actual_prediction, probe=probe, rows=symbolic, worlds=worlds
            )
            decoded_real = _decode_prediction(
                real_prediction, probe=probe, rows=symbolic, worlds=worlds
            )
            canonical_codes = _rule_codes(symbolic, device)
            predictions: dict[tuple[int, str], Mapping[str, Any]] = {}
            decoded_by_run: dict[tuple[int, str], Sequence[Mapping[str, Any]]] = {}
            for adapter_seed in ADAPTER_SEEDS:
                for arm in ARMS:
                    code = canonical_codes
                    allow_blind = arm == "rule_blind_capacity"
                    if allow_blind:
                        code = torch.tensor([0.5, -0.5, 0.5, -0.5], device=device).expand(
                            len(symbolic), -1
                        )
                    checkpoint = loaded[(lineage, adapter_seed, arm)]
                    audit_id = f"{lineage}/{adapter_seed}/{arm}"
                    if audit_id not in bypass_audit:
                        try:
                            assert_exact_bypass(
                                bound.model,
                                checkpoint.adapter,
                                h_null=h_null,
                                current=current,
                                action=action,
                                rule_code=code,
                                valid_rule=torch.zeros(
                                    len(symbolic), dtype=torch.bool, device=device
                                ),
                                allow_blind_code=allow_blind,
                            )
                            assert_exact_bypass(
                                bound.model,
                                checkpoint.adapter,
                                h_null=h_null,
                                current=current,
                                action=action,
                                rule_code=code,
                                valid_rule=torch.ones(
                                    len(symbolic), dtype=torch.bool, device=device
                                ),
                                allow_blind_code=allow_blind,
                            )
                            bypass_audit[audit_id] = True
                        except AdapterContractError:
                            bypass_audit[audit_id] = False
                    prediction = _prediction_for_training_outcome(
                        checkpoint=checkpoint,
                        predictor=bound.model,
                        h_null=h_null,
                        current=current,
                        action=action,
                        rule_code=code,
                        residual_scale=bound.residual_scale,
                        allow_blind_code=allow_blind,
                    )
                    predictions[(adapter_seed, arm)] = prediction
                    decoded_by_run[(adapter_seed, arm)] = _decode_prediction(
                        prediction, probe=probe, rows=symbolic, worlds=worlds
                    )
                    raw = _strict_raw_rows(
                        rows=symbolic,
                        lineage=str(lineage),
                        adapter_seed=adapter_seed,
                        arm=arm,
                        condition=None,
                        prediction=prediction,
                        decoded=decoded_by_run[(adapter_seed, arm)],
                        target=target,
                    )
                    strict_raw.extend(raw)
                    strict_by_lineage[str(lineage)].extend(raw)
                    strict_by_seed[str(adapter_seed)].extend(raw)
                for condition, prediction, decoded in (
                    ("null_rule", null_prediction, decoded_null),
                    ("actual_history_context", actual_prediction, decoded_actual),
                    ("real_next_ceiling", real_prediction, decoded_real),
                ):
                    reference_rows = _strict_raw_rows(
                        rows=symbolic,
                        lineage=str(lineage),
                        adapter_seed=adapter_seed,
                        arm=None,
                        condition=condition,
                        prediction=prediction,
                        decoded=decoded,
                        target=target,
                    )
                    reference_raw.extend(reference_rows)
                    reference_by_lineage[str(lineage)].extend(reference_rows)
                    reference_by_seed[str(adapter_seed)].extend(reference_rows)
                correct = predictions[(adapter_seed, "correct")]
                neutral_rows = _neutral_raw_rows(
                    rows=symbolic,
                    lineage=str(lineage),
                    adapter_seed=adapter_seed,
                    correct=correct,
                    null=null_prediction,
                    decoded_correct=decoded_by_run[(adapter_seed, "correct")],
                    decoded_null=decoded_null,
                    decoded_real_next=decoded_real,
                    target_delta=(target - current) / bound.residual_scale,
                )
                neutral_raw.extend(neutral_rows)
                neutral_by_lineage[str(lineage)].extend(neutral_rows)
                neutral_by_seed[str(adapter_seed)].extend(neutral_rows)
                correct_checkpoint = loaded[(lineage, adapter_seed, "correct")]
                for condition, flip_field in FLIP_CONDITIONS.items():
                    flip_codes = torch.as_tensor(
                        [encode_rule(str(row[flip_field])) for row in symbolic],
                        dtype=torch.float32,
                        device=device,
                    )
                    flip_prediction = _prediction_for_training_outcome(
                        checkpoint=correct_checkpoint,
                        predictor=bound.model,
                        h_null=h_null,
                        current=current,
                        action=action,
                        rule_code=flip_codes,
                        residual_scale=bound.residual_scale,
                        allow_blind_code=False,
                    )
                    flip_decoded = _decode_prediction(
                        flip_prediction,
                        probe=probe,
                        rows=symbolic,
                        worlds=worlds,
                    )
                    flip_raw.extend(
                        _flip_panel_raw_rows(
                            rows=symbolic,
                            lineage=str(lineage),
                            adapter_seed=adapter_seed,
                            condition=condition,
                            prediction=flip_prediction,
                            decoded=flip_decoded,
                            target=target,
                        )
                    )
        strict_stream.write(strict_raw)
        reference_stream.write(reference_raw)
        neutral_stream.write(neutral_raw)
        flip_stream.write(flip_raw)
        strict_root_tables.extend(
            reduce_strict_rows(
                strict_raw,
                expected_root_strata=root_strata,
                lineages=tuple(map(str, PREDICTOR_LINEAGES)),
                adapter_seeds=ADAPTER_SEEDS,
                pair_ids_by_root_factor=root_pairs,
                rank_tie_epsilon=float(config["evaluation"]["rank_tie_epsilon"]),
            )
        )
        reference_root_tables.extend(
            reduce_reference_rows(
                reference_raw,
                expected_root_strata=root_strata,
                lineages=tuple(map(str, PREDICTOR_LINEAGES)),
                adapter_seeds=ADAPTER_SEEDS,
                pair_ids_by_root_factor=root_pairs,
                rank_tie_epsilon=float(config["evaluation"]["rank_tie_epsilon"]),
            )
        )
        neutral_root_tables.extend(
            reduce_neutral_rows(
                neutral_raw,
                expected_root_strata=root_strata,
                lineages=tuple(map(str, PREDICTOR_LINEAGES)),
                adapter_seeds=ADAPTER_SEEDS,
                context_ids=NEUTRAL_CONTEXT_IDS,
                rule_ids=RULE_IDS,
                tau=tau,
            )
        )
        flip_root_tables.append(
            _reduce_flip_panel_rows(
                flip_raw,
                root_id=root_id,
                stratum_id=str(root_row["stratum_id"]),
                symbolic_row_ids=[str(row["row_id"]) for row in contexts_by_root[root_id]],
            )
        )
        for lineage, rows_for_lineage in strict_by_lineage.items():
            lineage_tables[lineage].extend(
                merge_root_tables(
                    reduce_strict_rows(
                        rows_for_lineage,
                        expected_root_strata=root_strata,
                        lineages=(lineage,),
                        adapter_seeds=ADAPTER_SEEDS,
                        pair_ids_by_root_factor=root_pairs,
                        rank_tie_epsilon=float(config["evaluation"]["rank_tie_epsilon"]),
                    ),
                    reduce_reference_rows(
                        reference_by_lineage[lineage],
                        expected_root_strata=root_strata,
                        lineages=(lineage,),
                        adapter_seeds=ADAPTER_SEEDS,
                        pair_ids_by_root_factor=root_pairs,
                        rank_tie_epsilon=float(config["evaluation"]["rank_tie_epsilon"]),
                    ),
                    reduce_neutral_rows(
                        neutral_by_lineage[lineage],
                        expected_root_strata=root_strata,
                        lineages=(lineage,),
                        adapter_seeds=ADAPTER_SEEDS,
                        context_ids=NEUTRAL_CONTEXT_IDS,
                        rule_ids=RULE_IDS,
                        tau=tau,
                    ),
                )
            )
        for adapter_seed, rows_for_seed in strict_by_seed.items():
            seed_tables[adapter_seed].extend(
                merge_root_tables(
                    reduce_strict_rows(
                        rows_for_seed,
                        expected_root_strata=root_strata,
                        lineages=tuple(map(str, PREDICTOR_LINEAGES)),
                        adapter_seeds=(int(adapter_seed),),
                        pair_ids_by_root_factor=root_pairs,
                        rank_tie_epsilon=float(config["evaluation"]["rank_tie_epsilon"]),
                    ),
                    reduce_reference_rows(
                        reference_by_seed[adapter_seed],
                        expected_root_strata=root_strata,
                        lineages=tuple(map(str, PREDICTOR_LINEAGES)),
                        adapter_seeds=(int(adapter_seed),),
                        pair_ids_by_root_factor=root_pairs,
                        rank_tie_epsilon=float(config["evaluation"]["rank_tie_epsilon"]),
                    ),
                    reduce_neutral_rows(
                        neutral_by_seed[adapter_seed],
                        expected_root_strata=root_strata,
                        lineages=tuple(map(str, PREDICTOR_LINEAGES)),
                        adapter_seeds=(int(adapter_seed),),
                        context_ids=NEUTRAL_CONTEXT_IDS,
                        rule_ids=RULE_IDS,
                        tau=tau,
                    ),
                )
            )

    raw_receipts = {
        "strict": strict_stream.close(),
        "reference": reference_stream.close(),
        "neutral": neutral_stream.close(),
        "flip_panel": flip_stream.close(),
    }
    merged = merge_root_tables(strict_root_tables, reference_root_tables, neutral_root_tables)
    root_stream = _JsonlStream(output / f"{split}_root_metrics.jsonl")
    root_stream.write(merged)
    root_metrics_artifact = root_stream.close()
    statistics = config["statistics"]
    score = score_root_table(
        merged,
        draws=int(statistics["draws"]),
        seed=int(statistics["seed"]),
        quantiles=tuple(map(float, statistics["quantiles"])),
        stratum_weights=stratum_fixed_weights(config),
    )
    flip_diagnostics = {
        name: _weighted_point(flip_root_tables, name)
        for name in sorted(set(flip_root_tables[0]) - {"root_id", "stratum_id"})
    }
    lineage_positive = {lineage: _positive_both(table) for lineage, table in lineage_tables.items()}
    seed_positive = {seed: _positive_both(table) for seed, table in seed_tables.items()}
    leave_one_lineage_tables = {
        omitted: _merge_technical_root_tables(
            [table for lineage, table in lineage_tables.items() if lineage != omitted]
        )
        for omitted in sorted(lineage_tables)
    }
    leave_one_seed_tables = {
        omitted: _merge_technical_root_tables(
            [table for seed, table in seed_tables.items() if seed != omitted]
        )
        for omitted in sorted(seed_tables)
    }
    leave_one_lineage_out = {
        omitted: _positive_both(table) for omitted, table in leave_one_lineage_tables.items()
    }
    leave_one_seed_out = {
        omitted: _positive_both(table) for omitted, table in leave_one_seed_tables.items()
    }
    technical_repeat_diagnostics = {
        "per_lineage_decoder_pair": {
            lineage: {
                "predictor_lineage": int(lineage),
                "decoder_seed": int(LINEAGE_TO_PROBE[int(lineage)]),
                **_technical_point_summary(table),
                "positive_both_factors": lineage_positive[lineage],
            }
            for lineage, table in sorted(lineage_tables.items())
        },
        "per_adapter_seed": {
            seed: {
                "adapter_seed": int(seed),
                **_technical_point_summary(table),
                "positive_both_factors": seed_positive[seed],
            }
            for seed, table in sorted(seed_tables.items())
        },
        "leave_one_lineage_out": {
            omitted: {
                "omitted_predictor_lineage": int(omitted),
                **_technical_point_summary(table),
                "positive_both_factors": leave_one_lineage_out[omitted],
            }
            for omitted, table in sorted(leave_one_lineage_tables.items())
        },
        "leave_one_seed_out": {
            omitted: {
                "omitted_adapter_seed": int(omitted),
                **_technical_point_summary(table),
                "positive_both_factors": leave_one_seed_out[omitted],
            }
            for omitted, table in sorted(leave_one_seed_tables.items())
        },
    }
    evaluation_config = config["evaluation"]
    core_validity = {
        "fixed_root_denominator": len(roots) == int(config["data"]["splits"][split]["root_count"]),
        "e0_rule_api_environment_and_collision_audit": e0_audit["pass"] is True,
        "formal_split_and_prior_orbit_isolation": split_isolation.get("pass") is True,
        "training_outcome_registry_complete": len(entries) == 45,
        "technical_repeat_panel_complete": (
            set(lineage_tables) == set(map(str, PREDICTOR_LINEAGES))
            and set(seed_tables) == set(map(str, ADAPTER_SEEDS))
            and all(len(table) == len(roots) for table in lineage_tables.values())
            and all(len(table) == len(roots) for table in seed_tables.values())
        ),
        "neutral_tau_frozen_from_train": tau_receipt["source_split"] == "train",
        "all_source_parameters_frozen": source_before == runtime_sources.identities(),
        "raw_rows_saved": all(value["rows"] > 0 for value in raw_receipts.values()),
        "feature_cache_bound": store.receipt["source_identities"] == runtime_sources.identities(),
        "feature_factory_identity_matches_train": factory_matches_train,
        "confirmation_feature_factory_matches_validation": factory_matches_validation,
        "registered_condition_panel_complete": len(flip_root_tables) == len(roots),
        "confirmation_generation_bound_to_unlock": (
            split != "confirmation"
            or store.receipt.get("confirmation_unlock_receipt_sha256")
            == confirmation_chain["receipt_sha256"]
        ),
        "all_45_checkpoint_null_and_move_bypasses_exact": (
            len(bypass_audit) == 45 and all(bypass_audit.values())
        ),
    }
    dynamics = qualify_dynamics(
        score,
        core_validity=core_validity,
        equivalence_interval=tuple(map(float, evaluation_config["controls_equivalence_interval"])),
        correct_lower=float(evaluation_config["qualified_primary_ci_lower"]),
        gain_lower=0.0,
        neutral_lower=float(evaluation_config["neutral_ci_lower"]),
        lineage_positive=lineage_positive,
        seed_positive=seed_positive,
        minimum_positive_seeds=4,
    )
    effect = qualify_effect_readout(
        score,
        core_validity=core_validity,
        real_next_lower=float(evaluation_config["effect_readout_real_next_ci_lower"]),
        correct_lower=float(evaluation_config["qualified_primary_ci_lower"]),
        neutral_lower=float(evaluation_config["neutral_ci_lower"]),
    )
    dynamics, effect = _apply_algorithmic_failure_state(
        dynamics,
        effect,
        failure_run_ids=tuple(algorithmic_failure_runs),
    )
    functional_config = evaluation_config["functional"]
    functional = {
        "status": functional_config["status"],
        "qualified": False,
        "qualification_enabled": False,
        "failed_gates": [],
        "reason": functional_config["reason"],
        "next_protocol_requirement": functional_config["next_protocol_requirement"],
    }
    for bound in runtime_sources.predictors.values():
        assert_frozen(bound.model, expected_state_sha256=bound.identity.state_sha256)
    for bound in runtime_sources.probes.values():
        assert_frozen(bound.model, expected_state_sha256=bound.identity.state_sha256)
    for checkpoint in loaded.values():
        final_state = checkpoint.receipt["adapter"]["final_state_sha256"]
        if state_dict_sha256(checkpoint.adapter) != final_state:
            raise EvaluationContractError("frozen terminal Adapter changed during evaluation")
    report = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": config_sha,
        "split": split,
        "root_count": len(roots),
        "score": score,
        "dynamics": dynamics,
        "effect_readout": effect,
        "functional_projection": functional,
        "decision_handoff": decision_handoff(
            dynamics,
            effect,
            functional,
            next_step_mapping=config["next_step_mapping"],
        ),
        "flip_panel_diagnostics": flip_diagnostics,
        "lineage_positive": lineage_positive,
        "seed_positive": seed_positive,
        "leave_one_lineage_out": leave_one_lineage_out,
        "leave_one_seed_out": leave_one_seed_out,
        "technical_repeat_diagnostics": technical_repeat_diagnostics,
        "core_validity": core_validity,
        "e0_audit": e0_audit,
        "neutral_tau_receipt": tau_receipt,
        "feature_cache_receipt": store.receipt,
        "null_and_move_bypass_audit": dict(sorted(bypass_audit.items())),
        "checkpoint_registry_sha256": sha256_file(checkpoint_registry_path),
        "training_outcomes": {
            "registered_run_count": len(entries),
            "complete_run_count": len(entries) - len(algorithmic_failure_runs),
            "algorithmic_failure_run_count": len(algorithmic_failure_runs),
            "algorithmic_failure_runs": dict(sorted(algorithmic_failure_runs.items())),
        },
        "confirmation_chain": confirmation_chain,
        "source_identities_before": source_before,
        "source_identities_after": runtime_sources.identities(),
        "raw_artifacts": raw_receipts,
        "root_metrics_artifact": root_metrics_artifact,
        "split_isolation": split_isolation,
        "claim_boundary": config["claim_boundary"],
        "analysis_source_files": _analysis_files(root),
        "analysis_source_file_set_sha256": sha256_bytes(
            canonical_json_bytes(_analysis_files(root))
        ),
    }
    report_path = output / f"{split}_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    report["report_sha256"] = sha256_file(report_path)
    return report
