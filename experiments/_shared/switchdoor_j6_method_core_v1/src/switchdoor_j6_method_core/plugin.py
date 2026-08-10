from __future__ import annotations

import importlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .adapters import (
    PublicRuleInput,
    RuleTrainingInput,
    input_artifact_identity,
    load_rule_examples,
    sanitize_rule_examples,
)
from .alignment import (
    AlignmentTrainingInput,
    audit_alignment_sources_against_data,
    generate_broad_alignment_records,
    load_alignment_sources,
    sanitize_alignment_records,
)
from .artifacts import validate_checkpoint_artifact
from .contract import EXPECTED_RECIPE_IDS, load_suite_config
from .domain import RULE_ORDER, RULE_VALUE_WEIGHTS
from .errors import ContractError
from .initialization import validate_runtime_initialization
from .io import (
    read_json,
    sha256_file,
    sha256_json,
    write_json,
    write_jsonl,
)
from .prompts import prompt_contract_identity
from .runner import validate_execution_attestation
from .schedule import (
    FrozenSchedule,
    build_alignment_schedule,
    build_rule_schedule,
    remap_schedule,
)
from .scoring import score_rule_predictions, select_rule_candidate


@dataclass(frozen=True, slots=True)
class TrainingRequest:
    suite_config: Mapping[str, Any]
    runtime: Mapping[str, Any]
    seed: int
    rule_training_examples: Sequence[RuleTrainingInput]
    alignment_records: Sequence[AlignmentTrainingInput]
    alignment_schedule: FrozenSchedule
    rule_schedule: FrozenSchedule
    alignment_family_weights: Mapping[str, float]
    scientific_bindings: Mapping[str, str]
    data_dir: Path
    latent_dir: Path
    output_dir: Path


@dataclass(frozen=True, slots=True)
class EvaluationRequest:
    suite_config: Mapping[str, Any]
    runtime: Mapping[str, Any]
    checkpoint_receipt: Mapping[str, Any]
    examples: Sequence[PublicRuleInput]
    split: str
    data_dir: Path
    latent_dir: Path
    output_dir: Path


class MethodPlugin(Protocol):
    recipe_id: str

    def train(self, request: TrainingRequest) -> Mapping[str, Any]:
        """Run alignment plus rule SFT and return the frozen training receipt."""

    def evaluate(self, request: EvaluationRequest) -> Sequence[Mapping[str, Any]]:
        """Return one prediction row for every supplied RuleExample."""


def load_plugin(path: str) -> MethodPlugin:
    if not isinstance(path, str) or path.count(":") != 1:
        raise ContractError("plugin must be written as module:factory")
    module_name, attribute = path.split(":", 1)
    try:
        factory = getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as exc:
        raise ContractError(f"could not resolve method plugin: {path}") from exc
    if not callable(factory):
        raise ContractError("method plugin factory is not callable")
    plugin = factory()
    recipe_id = getattr(plugin, "recipe_id", None)
    if (
        recipe_id not in EXPECTED_RECIPE_IDS
        or not callable(getattr(plugin, "train", None))
        or not callable(getattr(plugin, "evaluate", None))
    ):
        raise ContractError("method plugin does not implement the shared protocol")
    return plugin


def _ensure_empty_output(path: str | Path) -> Path:
    destination = Path(path)
    if destination.exists() and any(destination.iterdir()):
        raise ContractError(f"refusing to mix outputs in non-empty directory: {path}")
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _validate_training_receipt(
    value: Mapping[str, Any],
    *,
    plugin: MethodPlugin,
    seed: int,
    config: Mapping[str, Any],
    expected_bindings: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    required = {
        "recipe_id",
        "training_seed",
        "alignment_epochs",
        "rule_sft_epochs",
        "checkpoint_identity",
        "checkpoint_path",
        "completed",
        "non_finite_steps",
        "performance_gate",
    }
    if not required <= set(value):
        raise ContractError("plugin training receipt lacks required fields")
    from .io import is_sha256

    if (
        value.get("recipe_id") != plugin.recipe_id
        or value.get("training_seed") != seed
        or value.get("alignment_epochs") != config["training"]["alignment_epochs"]
        or value.get("rule_sft_epochs") != config["training"]["rule_sft_epochs"]
        or not is_sha256(value.get("checkpoint_identity"))
        or not isinstance(value.get("checkpoint_path"), str)
        or not value["checkpoint_path"]
        or value.get("completed") is not True
        or value.get("non_finite_steps") != 0
        or value.get("performance_gate") is not None
    ):
        raise ContractError("plugin training receipt violates the common budget")
    result = dict(value)
    try:
        # This is also a compact JSON-serializability check for lineage extras.
        from .io import canonical_json

        canonical_json(result)
    except (TypeError, ValueError) as exc:
        raise ContractError("plugin receipt extras must be JSON-serializable") from exc
    bindings = result.get("scientific_bindings")
    if not isinstance(bindings, Mapping):
        raise ContractError("plugin receipt lacks scientific bindings")
    if expected_bindings is not None and any(
        bindings.get(key) != expected for key, expected in expected_bindings.items()
    ):
        raise ContractError("plugin receipt differs from current scientific bindings")
    recipe_scope = config["recipe_contracts"][plugin.recipe_id]
    expected_scope = [
        *(f"alignment:{value}" for value in recipe_scope["alignment_trainable_scope"]),
        *(f"rule_sft:{value}" for value in recipe_scope["rule_trainable_scope"]),
    ]
    validate_checkpoint_artifact(
        result["checkpoint_path"],
        expected_identity=result["checkpoint_identity"],
        expected_protocol_id=config["protocol_id"],
        expected_recipe_id=plugin.recipe_id,
        expected_seed=seed,
        expected_bindings=expected_bindings or bindings,
        expected_trainable_scope=expected_scope,
    )
    result["scientific_bindings"] = dict(bindings)
    return result


def run_plugin_training(
    *,
    plugin_path: str,
    config_path: str | Path,
    runtime_path: str | Path,
    data_dir: str | Path,
    latent_dir: str | Path,
    alignment_sources_path: str | Path,
    seed: int,
    output_dir: str | Path,
    formal: bool = True,
) -> dict[str, Any]:
    config = load_suite_config(config_path)
    runtime = read_json(runtime_path)
    if formal and runtime.get("backend_factory") == (
        "switchdoor_j6_method_core.smoke_backend:build_backend"
    ):
        raise ContractError("the deterministic smoke backend cannot run formally")
    plugin = load_plugin(plugin_path)
    if seed not in config["training"]["training_seeds"]:
        raise ContractError("training seed is not registered")
    train_examples = load_rule_examples(
        data_dir, latent_dir, "train", config, formal=formal
    )
    if formal:
        # ``load_rule_examples`` above already verified the complete latent
        # cache.  This second check is specifically the missing provenance
        # edge: observable supervision must be re-derived from current state
        # and history sidecars, without re-hashing every feature twice.
        audit_alignment_sources_against_data(
            alignment_sources_path,
            data_dir,
            config,
            splits=("train",),
            formal=True,
        )
    sources = [
        source
        for source in load_alignment_sources(alignment_sources_path)
        if source.split == "train"
    ]
    source_by_key = {(source.root_id, source.rule_id): source for source in sources}
    example_by_key = {
        (example.root_id, example.gold_rule_id): example for example in train_examples
    }
    if set(source_by_key) != set(example_by_key):
        raise ContractError("alignment sources and rule training roots/rules differ")
    for key, source in source_by_key.items():
        example = example_by_key[key]
        if source.frame_ids != example.frame_ids or source.actions != example.actions:
            raise ContractError("alignment and rule histories differ for one root/rule")
    alignment_records = generate_broad_alignment_records(sources)
    if formal:
        expected = config["data"]["root_counts"]["train"] * 36
        if len(alignment_records) != expected:
            raise ContractError("formal broad-alignment denominator differs")
    destination = _ensure_empty_output(output_dir)
    sanitized_alignment, alignment_private = sanitize_alignment_records(
        alignment_records
    )
    sanitized_rules, rule_private = sanitize_rule_examples(
        train_examples, include_supervision=True
    )
    if not all(isinstance(item, RuleTrainingInput) for item in sanitized_rules):
        raise AssertionError("training sanitization returned public-only examples")
    alignment_schedule = build_alignment_schedule(
        alignment_records,
        epochs=int(config["training"]["alignment_epochs"]),
        seed=seed,
    )
    alignment_key_map = {
        record.record_id: key for key, record in alignment_private.items()
    }
    alignment_schedule = remap_schedule(alignment_schedule, alignment_key_map)
    rule_schedule = build_rule_schedule(
        train_examples,
        epochs=int(config["training"]["rule_sft_epochs"]),
        seed=seed,
    )
    rule_key_map = {example.sample_id: key for key, example in rule_private.items()}
    rule_schedule = remap_schedule(rule_schedule, rule_key_map)
    execution_attestation = validate_execution_attestation(
        runtime.get("execution_attestation", {}), config
    )
    initialization = validate_runtime_initialization(
        runtime, seed=seed, recipe_id=plugin.recipe_id
    )
    scientific_bindings = {
        "suite_config_identity": sha256_json(config),
        "recipe_contract_identity": sha256_json(
            config["recipe_contracts"][plugin.recipe_id]
        ),
        "input_artifact_identity": input_artifact_identity(data_dir, latent_dir),
        "alignment_source_identity": sha256_file(alignment_sources_path),
        "encoder_contract_identity": config["encoder"][
            "feature_contract_semantic_sha256"
        ],
        "language_model_identity": sha256_json(config["language_model"]),
        "prompt_contract_identity": prompt_contract_identity(),
        "alignment_data_order_identity": alignment_schedule.identity,
        "rule_data_order_identity": rule_schedule.identity,
        "execution_attestation_identity": sha256_json(execution_attestation),
        "raw_initialization_identity": initialization["raw_initialization_identity"],
        "lora_initialization_identity": initialization["lora_initialization_identity"],
        "paired_stochastic_stream_identity": initialization[
            "paired_stochastic_stream_identity"
        ],
    }
    request = TrainingRequest(
        suite_config=config,
        runtime=runtime,
        seed=seed,
        rule_training_examples=sanitized_rules,  # type: ignore[arg-type]
        alignment_records=sanitized_alignment,
        alignment_schedule=alignment_schedule,
        rule_schedule=rule_schedule,
        alignment_family_weights=config["data"]["broad_alignment"][
            "family_loss_weights"
        ],
        scientific_bindings=scientific_bindings,
        data_dir=Path(data_dir),
        latent_dir=Path(latent_dir),
        output_dir=destination,
    )
    receipt = _validate_training_receipt(
        plugin.train(request),
        plugin=plugin,
        seed=seed,
        config=config,
        expected_bindings=scientific_bindings,
    )
    write_json(destination / "training_receipt.json", receipt)
    return receipt


def run_plugin_evaluation(
    *,
    plugin_path: str,
    config_path: str | Path,
    runtime_path: str | Path,
    data_dir: str | Path,
    latent_dir: str | Path,
    split: str,
    checkpoint_receipt_path: str | Path,
    output_dir: str | Path,
    confirmation_authorization_path: str | Path | None = None,
    checkpoint_registry_path: str | Path | None = None,
    confirmation_registry_path: str | Path | None = None,
    formal: bool = True,
) -> dict[str, Any]:
    config = load_suite_config(config_path)
    runtime = read_json(runtime_path)
    if formal and runtime.get("backend_factory") == (
        "switchdoor_j6_method_core.smoke_backend:build_backend"
    ):
        raise ContractError("the deterministic smoke backend cannot run formally")
    plugin = load_plugin(plugin_path)
    confirmation_binding: dict[str, Any] = {}
    checkpoint = read_json(checkpoint_receipt_path)
    seed = checkpoint.get("training_seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ContractError("checkpoint receipt lacks a training seed")
    execution_attestation = validate_execution_attestation(
        runtime.get("execution_attestation", {}), config
    )
    current_bindings = {
        "suite_config_identity": sha256_json(config),
        "recipe_contract_identity": sha256_json(
            config["recipe_contracts"][plugin.recipe_id]
        ),
        "input_artifact_identity": input_artifact_identity(data_dir, latent_dir),
        "encoder_contract_identity": config["encoder"][
            "feature_contract_semantic_sha256"
        ],
        "language_model_identity": sha256_json(config["language_model"]),
        "prompt_contract_identity": prompt_contract_identity(),
        "execution_attestation_identity": sha256_json(execution_attestation),
    }
    checkpoint = _validate_training_receipt(
        checkpoint,
        plugin=plugin,
        seed=seed,
        config=config,
        expected_bindings=current_bindings,
    )
    if split == "confirmation":
        if (
            confirmation_authorization_path is None
            or checkpoint_registry_path is None
            or confirmation_registry_path is None
        ):
            raise ContractError(
                "confirmation needs authorization plus both live registries"
            )
        from .registry import (
            validate_checkpoint_registry,
            validate_confirmation_authorization,
            validate_confirmation_registry,
        )

        authorization = validate_confirmation_authorization(
            confirmation_authorization_path, config
        )
        registry = validate_checkpoint_registry(checkpoint_registry_path, config)
        panel = validate_confirmation_registry(confirmation_registry_path, config)
        if authorization["checkpoint_registry_sha256"] != registry["registry_sha256"]:
            raise ContractError(
                "confirmation authorization names another checkpoint grid"
            )
        if authorization["confirmation_registry_sha256"] != panel["registry_sha256"]:
            raise ContractError("confirmation authorization names another live panel")
        if any(
            authorization[key] != panel[key]
            for key in (
                "panel_status",
                "labels_sealed",
                "independent_confirmation_claim_allowed",
                "claim_scope",
            )
        ):
            raise ContractError("confirmation authorization panel status differs")
        if panel["data_identity"] != input_artifact_identity(data_dir, latent_dir):
            raise ContractError(
                "confirmation panel is not bound to the current data/latents"
            )
        members = {
            (entry["recipe_id"], entry["training_seed"]): entry
            for entry in registry["entries"]
        }
        member = members.get((plugin.recipe_id, seed))
        if (
            member is None
            or member["checkpoint_identity"] != checkpoint["checkpoint_identity"]
        ):
            raise ContractError(
                "confirmation checkpoint is not the registered grid member"
            )
        confirmation_binding = {
            "checkpoint_registry_sha256": registry["registry_sha256"],
            "confirmation_registry_sha256": panel["registry_sha256"],
            "confirmation_authorization_sha256": authorization["authorization_sha256"],
            "panel_status": panel["panel_status"],
            "labels_sealed": panel["labels_sealed"],
            "independent_confirmation_claim_allowed": panel[
                "independent_confirmation_claim_allowed"
            ],
            "claim_scope": panel["claim_scope"],
        }
    private_examples = load_rule_examples(
        data_dir,
        latent_dir,
        split,
        config,
        confirmation_authorization=confirmation_authorization_path,
        formal=formal,
    )
    if split == "confirmation":
        assert confirmation_registry_path is not None
        from .registry import validate_confirmation_registry

        panel = validate_confirmation_registry(confirmation_registry_path, config)
        actual_roots: dict[str, list[str]] = {}
        for stratum in config["data"]["confirmation_strata"]:
            actual_roots[stratum] = sorted(
                {
                    example.root_id
                    for example in private_examples
                    if example.stratum == stratum
                }
            )
        if actual_roots != panel["root_ids_by_stratum"]:
            raise ContractError("live confirmation roots/strata differ from the panel")
    public_examples, private_sidecar = sanitize_rule_examples(
        private_examples, include_supervision=False
    )
    if not all(isinstance(item, PublicRuleInput) for item in public_examples):
        raise AssertionError("evaluation sanitization returned supervised examples")
    destination = _ensure_empty_output(output_dir)
    request = EvaluationRequest(
        suite_config=config,
        runtime=runtime,
        checkpoint_receipt=checkpoint,
        examples=public_examples,  # type: ignore[arg-type]
        split=split,
        data_dir=Path(data_dir),
        latent_dir=Path(latent_dir),
        output_dir=destination,
    )
    rows = [dict(value) for value in plugin.evaluate(request)]
    expected = {example.record_key: example for example in public_examples}
    if len(rows) != len(expected):
        raise ContractError("plugin evaluation changed the fixed denominator")
    seen: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for row in rows:
        record_key = row.get("record_key")
        if record_key not in expected or record_key in seen:
            raise ContractError("plugin prediction record key differs")
        seen.add(str(record_key))
        if set(row) != {"record_key", "candidate_field_scores"}:
            raise ContractError("plugin must return only a key and four field scores")
        fields = row.get("candidate_field_scores")
        if not isinstance(fields, Mapping) or set(fields) != set(RULE_ORDER):
            raise ContractError("plugin must score all four rule candidates")
        candidate_scores: dict[str, float] = {}
        normalized_fields: dict[str, dict[str, float]] = {}
        for rule_id in RULE_ORDER:
            values = fields[rule_id]
            if not isinstance(values, Mapping) or set(values) != set(
                RULE_VALUE_WEIGHTS
            ):
                raise ContractError("candidate field scores differ")
            parsed = {field: float(values[field]) for field in RULE_VALUE_WEIGHTS}
            if any(not math.isfinite(value) for value in parsed.values()):
                raise ContractError("candidate field score is non-finite")
            normalized_fields[rule_id] = parsed
            candidate_scores[rule_id] = sum(
                RULE_VALUE_WEIGHTS[field] * parsed[field]
                for field in RULE_VALUE_WEIGHTS
            )
        predicted, normalized_scores = select_rule_candidate(candidate_scores)
        private = private_sidecar[str(record_key)]
        normalized.append(
            {
                "sample_id": private.sample_id,
                "root_id": private.root_id,
                "stratum": private.stratum,
                "gold_rule_id": private.gold_rule_id,
                "predicted_rule_id": predicted,
                "candidate_field_scores": normalized_fields,
                "candidate_scores": normalized_scores,
            }
        )
    report = score_rule_predictions(normalized)
    report.update(
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "recipe_id": plugin.recipe_id,
            "training_seed": seed,
            "split": split,
            "checkpoint_identity": checkpoint["checkpoint_identity"],
            **confirmation_binding,
        }
    )
    write_jsonl(destination / "predictions.jsonl", normalized)
    write_json(destination / "report.json", report)
    return report
