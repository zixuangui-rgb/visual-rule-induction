from __future__ import annotations

import importlib
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .adapters import PublicRuleInput
from .alignment import (
    ObservableCandidateAnnotation,
    observable_candidate_annotations,
)
from .artifacts import (
    alignment_artifact_identity,
    checkpoint_artifact_identity,
    validate_alignment_artifact,
    write_alignment_meta,
    write_training_meta,
)
from .domain import (
    RULE_FIELDS,
    RULE_ORDER,
    RULE_VALUE_WEIGHTS,
    canonical_rule_candidates,
)
from .errors import ContractError
from .io import canonical_json, sha256_json
from .prompts import prompt_contract
from .semantic import factor_balanced_candidate_score, value_character_spans


@dataclass(frozen=True, slots=True)
class MethodRuntimeSpec:
    """Method-only hooks; the core retains schedule, reduction and stage control."""

    recipe_id: str
    method_hooks: Any = None
    method_config: Mapping[str, Any] | None = None
    lineage: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class AlignmentBatchItem:
    record_key: str
    latent_frame_ids: tuple[str, ...]
    model_input: Mapping[str, Any]
    family: str
    target_text: str
    target_value_spans: Mapping[str, tuple[int, int]]
    observable_candidates: tuple[ObservableCandidateAnnotation, ...]
    semantic_atoms: tuple[Any, ...]
    eligible_mutations: tuple[Any, ...]
    loss_weight: float


@dataclass(frozen=True, slots=True)
class AlignmentBatch:
    epoch_index: int
    update_index: int
    items: tuple[AlignmentBatchItem, ...]
    objectives: tuple[str, ...]
    optimizer: Mapping[str, Any]
    prompt: Mapping[str, Any]
    loss_reduction: str
    contract_identity: str


@dataclass(frozen=True, slots=True)
class RuleBatchItem:
    record_key: str
    public_input: PublicRuleInput
    target_text: str
    target_value_spans: Mapping[str, tuple[int, int]]
    loss_weight: float


@dataclass(frozen=True, slots=True)
class RuleBatch:
    epoch_index: int
    update_index: int
    items: tuple[RuleBatchItem, ...]
    field_weights: Mapping[str, float]
    optimizer: Mapping[str, Any]
    prompt: Mapping[str, Any]
    loss_reduction: str
    contract_identity: str


class TensorBackend(Protocol):
    """Only server/model tensor operations are replaceable.

    Each step must execute the supplied batch and loss contract verbatim.  The
    backend may adapt devices, microbatching and kernels, but may not reorder or
    resample records, change targets, normalize fields differently, or add gates.
    """

    def execution_attestation(self) -> Mapping[str, Any]: ...

    def begin_alignment(
        self, *, context: Mapping[str, Any], method: MethodRuntimeSpec
    ) -> Mapping[str, Any]: ...

    def alignment_step(self, batch: AlignmentBatch) -> Mapping[str, Any]: ...

    def save_alignment_checkpoint(
        self, *, context: Mapping[str, Any], method: MethodRuntimeSpec
    ) -> Mapping[str, Any]: ...

    def begin_rule_sft(
        self, *, context: Mapping[str, Any], method: MethodRuntimeSpec
    ) -> Mapping[str, Any]: ...

    def rule_step(self, batch: RuleBatch) -> Mapping[str, Any]: ...

    def save_checkpoint(
        self, *, context: Mapping[str, Any], method: MethodRuntimeSpec
    ) -> Mapping[str, Any]: ...

    def load_checkpoint(self, *, context: Mapping[str, Any]) -> Mapping[str, Any]: ...

    def candidate_token_log_likelihoods(
        self, *, examples: Sequence[PublicRuleInput], context: Mapping[str, Any]
    ) -> Sequence[Mapping[str, Any]]: ...


EXECUTION_ATTESTATION_FIELDS = (
    "model_id",
    "model_revision",
    "tokenizer_id",
    "tokenizer_revision",
    "thinking",
    "start_from_original_pretrained_checkpoint",
    "base_weights_frozen",
    "token_embeddings_frozen",
    "lm_head_frozen",
    "encoder_model_id",
    "encoder_source_commit",
    "encoder_checkpoint_sha256",
    "encoder_frozen",
    "verification_basis",
)


def validate_execution_attestation(
    value: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    if set(value) != set(EXECUTION_ATTESTATION_FIELDS):
        raise ContractError("execution attestation fields differ")
    llm = config["language_model"]
    encoder = config["encoder"]
    expected = {
        "model_id": llm["model_id"],
        "model_revision": llm["revision"],
        "tokenizer_id": llm["tokenizer_id"],
        "tokenizer_revision": llm["tokenizer_revision"],
        "thinking": False,
        "start_from_original_pretrained_checkpoint": True,
        "base_weights_frozen": True,
        "token_embeddings_frozen": True,
        "lm_head_frozen": True,
        "encoder_model_id": encoder["model_id"],
        "encoder_source_commit": encoder["source_commit"],
        "encoder_checkpoint_sha256": encoder["checkpoint_sha256"],
        "encoder_frozen": True,
    }
    if any(
        value.get(key) != expected_value for key, expected_value in expected.items()
    ):
        raise ContractError("live model/encoder attestation differs from the suite")
    if value.get("verification_basis") not in {
        "programmatically_verified",
        "trusted_server_attestation",
    }:
        raise ContractError("execution attestation must state its verification basis")
    normalized = dict(value)
    canonical_json(normalized)
    return normalized


def load_tensor_backend(
    runtime: Mapping[str, Any],
    *,
    suite_config: Mapping[str, Any],
    method: MethodRuntimeSpec,
) -> TensorBackend:
    path = runtime.get("backend_factory")
    if not isinstance(path, str) or path.count(":") != 1:
        raise ContractError("runtime.backend_factory must be module:factory")
    module_name, attribute = path.split(":", 1)
    try:
        factory = getattr(importlib.import_module(module_name), attribute)
        backend = factory(
            runtime=dict(runtime),
            suite_config=suite_config,
            method=method,
        )
    except (ImportError, AttributeError, TypeError) as exc:
        raise ContractError("could not construct the narrow tensor backend") from exc
    required = (
        "execution_attestation",
        "begin_alignment",
        "alignment_step",
        "save_alignment_checkpoint",
        "begin_rule_sft",
        "rule_step",
        "save_checkpoint",
        "load_checkpoint",
        "candidate_token_log_likelihoods",
    )
    if any(not callable(getattr(backend, name, None)) for name in required):
        raise ContractError("tensor backend does not implement the narrow protocol")
    return backend


def _optimizer(
    config: Mapping[str, Any], stage: str, *, total_updates: int
) -> dict[str, Any]:
    training = config["training"]
    learning_rate = (
        training["alignment_learning_rate"]
        if stage == "alignment"
        else training["rule_lora_learning_rate"]
    )
    return {
        "name": training["optimizer"],
        "learning_rate": learning_rate,
        "scheduler": training["scheduler"],
        "warmup_ratio": training["warmup_ratio"],
        "weight_decay": training["weight_decay"],
        "max_grad_norm": training["max_grad_norm"],
        "total_updates": total_updates,
    }


def _step_receipt(value: Mapping[str, Any], contract_identity: str) -> float:
    if set(value) != {"contract_identity", "loss", "optimizer_step"}:
        raise ContractError("backend step receipt fields differ")
    loss = float(value.get("loss"))
    if (
        value.get("contract_identity") != contract_identity
        or value.get("optimizer_step") is not True
        or not math.isfinite(loss)
    ):
        raise ContractError("backend did not execute one finite registered step")
    return loss


def _alignment_batches(request: Any, recipe_id: str) -> tuple[AlignmentBatch, ...]:
    records = {item.record_key: item for item in request.alignment_records}
    if len(records) != len(request.alignment_records):
        raise ContractError("alignment training keys are duplicated")
    batch_size = int(
        request.suite_config["training"]["alignment_global_effective_batch"]
    )
    total_updates = sum(
        (len(order) + batch_size - 1) // batch_size
        for order in request.alignment_schedule.epochs
    )
    family_weights = dict(request.alignment_family_weights)
    batches: list[AlignmentBatch] = []
    update = 0
    for epoch_index, order in enumerate(request.alignment_schedule.epochs):
        if len(order) != len(records) or set(order) != set(records):
            raise ContractError("alignment schedule changed its epoch denominator")
        for offset in range(0, len(order), batch_size):
            keys = order[offset : offset + batch_size]
            if len(keys) != batch_size:
                raise ContractError("alignment batch must contain two complete roots")
            cells: dict[tuple[str, str], int] = Counter(
                (records[key].family, records[key].balance_root_key) for key in keys
            )
            roots_by_family: dict[str, set[str]] = defaultdict(set)
            for family, root_key in cells:
                roots_by_family[family].add(root_key)
            if (
                set(roots_by_family) != set(family_weights)
                or any(len(roots) != 2 for roots in roots_by_family.values())
                or len(
                    {
                        record.balance_root_key
                        for record in (records[key] for key in keys)
                    }
                )
                != 2
            ):
                raise ContractError(
                    "alignment batch must preserve two complete 36-record root blocks"
                )
            raw_weights = {
                key: family_weights[records[key].family]
                / len(roots_by_family[records[key].family])
                / cells[(records[key].family, records[key].balance_root_key)]
                for key in keys
            }
            normalizer = sum(raw_weights.values())
            items: list[AlignmentBatchItem] = []
            for key in keys:
                record = records[key]
                candidates = observable_candidate_annotations(record)  # structural API
                items.append(
                    AlignmentBatchItem(
                        record_key=key,
                        latent_frame_ids=record.frame_ids,
                        model_input=record.model_input_payload(),
                        family=record.family,
                        target_text=record.target_text,
                        target_value_spans=candidates[0].value_spans_by_fact_path,
                        observable_candidates=candidates,
                        semantic_atoms=record.semantic_atoms,
                        eligible_mutations=record.eligible_mutations,
                        loss_weight=raw_weights[key] / normalizer,
                    )
                )
            payload = {
                "stage": "alignment",
                "recipe_id": recipe_id,
                "epoch_index": epoch_index,
                "update_index": update,
                "record_keys": list(keys),
                "loss_weights": [item.loss_weight for item in items],
                "objectives": request.suite_config["recipe_contracts"][recipe_id][
                    "alignment_objectives"
                ],
                "loss_reduction": request.suite_config["data"]["broad_alignment"][
                    "loss_reduction"
                ],
            }
            identity = sha256_json(payload)
            batches.append(
                AlignmentBatch(
                    epoch_index=epoch_index,
                    update_index=update,
                    items=tuple(items),
                    objectives=tuple(payload["objectives"]),
                    optimizer=_optimizer(
                        request.suite_config,
                        "alignment",
                        total_updates=total_updates,
                    ),
                    prompt=prompt_contract(),
                    loss_reduction=str(payload["loss_reduction"]),
                    contract_identity=identity,
                )
            )
            update += 1
    return tuple(batches)


def _rule_batches(request: Any) -> tuple[RuleBatch, ...]:
    records = {item.public.record_key: item for item in request.rule_training_examples}
    if len(records) != len(request.rule_training_examples):
        raise ContractError("rule training keys are duplicated")
    batch_size = int(request.suite_config["training"]["rule_global_effective_batch"])
    total_updates = sum(
        (len(order) + batch_size - 1) // batch_size
        for order in request.rule_schedule.epochs
    )
    batches: list[RuleBatch] = []
    update = 0
    for epoch_index, order in enumerate(request.rule_schedule.epochs):
        if len(order) != len(records) or set(order) != set(records):
            raise ContractError("rule schedule changed its epoch denominator")
        for offset in range(0, len(order), batch_size):
            keys = order[offset : offset + batch_size]
            targets = Counter(records[key].supervision_target for key in keys)
            expected_targets = set(canonical_rule_candidates())
            if set(targets) != expected_targets or len(set(targets.values())) != 1:
                raise ContractError("rule optimizer batch is not factor/rule balanced")
            items = tuple(
                RuleBatchItem(
                    record_key=key,
                    public_input=records[key].public,
                    target_text=records[key].supervision_target,
                    target_value_spans=value_character_spans(
                        records[key].supervision_target, tuple(RULE_VALUE_WEIGHTS)
                    ),
                    loss_weight=1.0 / len(keys),
                )
                for key in keys
            )
            payload = {
                "stage": "rule_sft",
                "epoch_index": epoch_index,
                "update_index": update,
                "record_keys": list(keys),
                "field_weights": RULE_VALUE_WEIGHTS,
                "loss_reduction": "mean_tokens_then_sample_then_equal_rule_fields",
            }
            identity = sha256_json(payload)
            batches.append(
                RuleBatch(
                    epoch_index=epoch_index,
                    update_index=update,
                    items=items,
                    field_weights=RULE_VALUE_WEIGHTS,
                    optimizer=_optimizer(
                        request.suite_config,
                        "rule_sft",
                        total_updates=total_updates,
                    ),
                    prompt=prompt_contract(),
                    loss_reduction=str(payload["loss_reduction"]),
                    contract_identity=identity,
                )
            )
            update += 1
    return tuple(batches)


def run_two_stage_training(
    request: Any,
    *,
    backend: TensorBackend,
    method: MethodRuntimeSpec,
) -> dict[str, Any]:
    """Execute the frozen 2-epoch alignment + 5-epoch rank-16 LoRA protocol."""

    if method.recipe_id not in request.suite_config["recipe_contracts"]:
        raise ContractError("method recipe is not registered")
    recipe = request.suite_config["recipe_contracts"][method.recipe_id]
    actual_attestation = validate_execution_attestation(
        backend.execution_attestation(), request.suite_config
    )
    registered_attestation = validate_execution_attestation(
        request.runtime.get("execution_attestation", {}), request.suite_config
    )
    if actual_attestation != registered_attestation:
        raise ContractError("backend and runtime execution attestations differ")
    lineage = dict(method.lineage or {})
    if method.recipe_id == "j67.global16_distilled_student":
        if set(lineage) != {
            "teacher_alignment_checkpoint_path",
            "teacher_alignment_checkpoint_identity",
        }:
            raise ContractError(
                "J6.7 student requires one same-seed teacher alignment artifact"
            )
        teacher_binding_keys = (
            "suite_config_identity",
            "input_artifact_identity",
            "alignment_source_identity",
            "encoder_contract_identity",
            "language_model_identity",
            "prompt_contract_identity",
            "alignment_data_order_identity",
            "execution_attestation_identity",
        )
        validate_alignment_artifact(
            lineage["teacher_alignment_checkpoint_path"],
            expected_identity=lineage["teacher_alignment_checkpoint_identity"],
            expected_protocol_id=request.suite_config["protocol_id"],
            expected_recipe_id="j67.direct49_teacher",
            expected_seed=request.seed,
            expected_bindings={
                key: request.scientific_bindings[key] for key in teacher_binding_keys
            },
        )
    elif lineage:
        canonical_json(lineage)
    context = {
        "protocol_id": request.suite_config["protocol_id"],
        "recipe_id": method.recipe_id,
        "seed": request.seed,
        "recipe_contract": recipe,
        "scientific_bindings": request.scientific_bindings,
        "raw_projector_initialization": request.runtime["raw_projector_initialization"],
        "lora_initialization": request.runtime["lora_initialization"],
        "paired_stochastic_stream": request.runtime["paired_stochastic_stream"],
        "lineage": lineage,
        "method_config": dict(method.method_config or {}),
        "method_config_identity": sha256_json(dict(method.method_config or {})),
        # Host-side lookup only.  Frame IDs and paths must never be tokenized or
        # copied into the user prompt.
        "latent_dir": str(request.latent_dir.resolve()),
        "output_dir": str(request.output_dir),
    }
    alignment_begin = backend.begin_alignment(context=context, method=method)
    expected_alignment_scope = list(recipe["alignment_trainable_scope"])
    if (
        alignment_begin.get("trainable_scope") != expected_alignment_scope
        or alignment_begin.get("encoder_frozen") is not True
        or alignment_begin.get("language_model_frozen") is not True
        or alignment_begin.get("raw_initialization_identity")
        != request.scientific_bindings["raw_initialization_identity"]
    ):
        raise ContractError("alignment stage initialization differs")
    alignment_batches = _alignment_batches(request, method.recipe_id)
    alignment_losses = [
        _step_receipt(backend.alignment_step(batch), batch.contract_identity)
        for batch in alignment_batches
    ]
    alignment_saved = backend.save_alignment_checkpoint(context=context, method=method)
    alignment_path = alignment_saved.get("checkpoint_path")
    alignment_weight_files = alignment_saved.get("weight_files")
    alignment_method_metadata = alignment_saved.get("method_metadata", {})
    if (
        not isinstance(alignment_path, str)
        or not alignment_path
        or not isinstance(alignment_weight_files, Sequence)
        or isinstance(alignment_weight_files, (str, bytes))
        or not alignment_weight_files
        or not isinstance(alignment_method_metadata, Mapping)
    ):
        raise ContractError("backend alignment checkpoint payload differs")
    write_alignment_meta(
        alignment_path,
        protocol_id=request.suite_config["protocol_id"],
        recipe_id=method.recipe_id,
        training_seed=request.seed,
        bindings=request.scientific_bindings,
        trainable_scope=list(recipe["alignment_trainable_scope"]),
        weight_files=[str(value) for value in alignment_weight_files],
        raw_initialization_identity=request.scientific_bindings[
            "raw_initialization_identity"
        ],
        extra={
            "method_metadata": dict(alignment_method_metadata),
            "method_config_identity": context["method_config_identity"],
        },
    )
    alignment_identity = alignment_artifact_identity(alignment_path)
    rule_begin = backend.begin_rule_sft(context=context, method=method)
    if (
        rule_begin.get("trainable_scope") != list(recipe["rule_trainable_scope"])
        or rule_begin.get("projector_frozen") is not True
        or rule_begin.get("lora_rank") != request.suite_config["training"]["lora_rank"]
        or rule_begin.get("lora_initialization_identity")
        != request.scientific_bindings["lora_initialization_identity"]
        or rule_begin.get("paired_stochastic_stream_identity")
        != request.scientific_bindings["paired_stochastic_stream_identity"]
    ):
        raise ContractError("rule-SFT stage initialization differs")
    rule_batches = _rule_batches(request)
    rule_losses = [
        _step_receipt(backend.rule_step(batch), batch.contract_identity)
        for batch in rule_batches
    ]
    saved = backend.save_checkpoint(context=context, method=method)
    checkpoint_path = saved.get("checkpoint_path")
    weight_files = saved.get("weight_files")
    method_metadata = saved.get("method_metadata", {})
    if (
        not isinstance(checkpoint_path, str)
        or not checkpoint_path
        or not isinstance(weight_files, Sequence)
        or isinstance(weight_files, (str, bytes))
        or not weight_files
        or not isinstance(method_metadata, Mapping)
    ):
        raise ContractError("backend checkpoint payload differs")
    if Path(checkpoint_path).resolve() == Path(alignment_path).resolve():
        raise ContractError(
            "alignment and final checkpoints must be separate artifacts"
        )
    validate_alignment_artifact(
        alignment_path,
        expected_identity=alignment_identity,
        expected_protocol_id=request.suite_config["protocol_id"],
        expected_recipe_id=method.recipe_id,
        expected_seed=request.seed,
        expected_bindings=request.scientific_bindings,
    )
    trainable_scope = [
        *(f"alignment:{value}" for value in recipe["alignment_trainable_scope"]),
        *(f"rule_sft:{value}" for value in recipe["rule_trainable_scope"]),
    ]
    runner_audit = {
        "alignment_updates": len(alignment_batches),
        "rule_sft_updates": len(rule_batches),
        "alignment_batch_contract_identity": sha256_json(
            [batch.contract_identity for batch in alignment_batches]
        ),
        "rule_batch_contract_identity": sha256_json(
            [batch.contract_identity for batch in rule_batches]
        ),
        "alignment_loss_mean": sum(alignment_losses) / len(alignment_losses),
        "rule_loss_mean": sum(rule_losses) / len(rule_losses),
        "raw_initialization_identity": alignment_begin["raw_initialization_identity"],
        "lora_initialization_identity": rule_begin["lora_initialization_identity"],
        "paired_stochastic_stream_identity": rule_begin[
            "paired_stochastic_stream_identity"
        ],
        "execution_attestation": actual_attestation,
        "method_metadata": dict(method_metadata),
        "method_config_identity": context["method_config_identity"],
        "lineage": dict(method.lineage or {}),
        "alignment_checkpoint_identity": alignment_identity,
    }
    write_training_meta(
        checkpoint_path,
        protocol_id=request.suite_config["protocol_id"],
        recipe_id=method.recipe_id,
        training_seed=request.seed,
        alignment_epochs=request.suite_config["training"]["alignment_epochs"],
        rule_sft_epochs=request.suite_config["training"]["rule_sft_epochs"],
        bindings=request.scientific_bindings,
        trainable_scope=trainable_scope,
        weight_files=[str(value) for value in weight_files],
        extra={"runner_audit": runner_audit},
    )
    return {
        "recipe_id": method.recipe_id,
        "training_seed": request.seed,
        "alignment_epochs": 2,
        "rule_sft_epochs": 5,
        "checkpoint_identity": checkpoint_artifact_identity(checkpoint_path),
        "checkpoint_path": checkpoint_path,
        "completed": True,
        "non_finite_steps": 0,
        "performance_gate": None,
        "scientific_bindings": dict(request.scientific_bindings),
        "runner_audit": runner_audit,
        "alignment_checkpoint_path": alignment_path,
        "alignment_checkpoint_identity": alignment_identity,
    }


def run_candidate_evaluation(
    request: Any,
    *,
    backend: TensorBackend,
    method: MethodRuntimeSpec,
) -> list[dict[str, Any]]:
    """Return four factor scores; the private core joins labels and scores later."""

    actual_attestation = validate_execution_attestation(
        backend.execution_attestation(), request.suite_config
    )
    registered_attestation = validate_execution_attestation(
        request.runtime.get("execution_attestation", {}), request.suite_config
    )
    if actual_attestation != registered_attestation:
        raise ContractError("evaluation backend execution attestation differs")

    loaded = backend.load_checkpoint(
        context={
            "protocol_id": request.suite_config["protocol_id"],
            "recipe_id": method.recipe_id,
            "checkpoint_identity": request.checkpoint_receipt["checkpoint_identity"],
            "checkpoint_path": request.checkpoint_receipt["checkpoint_path"],
        }
    )
    if (
        loaded.get("checkpoint_identity")
        != request.checkpoint_receipt["checkpoint_identity"]
    ):
        raise ContractError("backend loaded a different checkpoint")
    raw = backend.candidate_token_log_likelihoods(
        examples=request.examples,
        context={
            "candidates": canonical_rule_candidates(),
            "rule_fields": RULE_FIELDS,
            "prompt": prompt_contract(),
        },
    )
    expected = {example.record_key for example in request.examples}
    if len(raw) != len(expected):
        raise ContractError("backend changed the evaluation denominator")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in raw:
        key = row.get("record_key")
        values = row.get("candidate_token_log_likelihoods")
        if key not in expected or key in seen or not isinstance(values, Mapping):
            raise ContractError("backend evaluation identity differs")
        seen.add(str(key))
        fields: dict[str, dict[str, float]] = {}
        for rule_id in RULE_ORDER:
            candidate = values.get(rule_id)
            if not isinstance(candidate, Mapping) or set(candidate) != set(
                RULE_VALUE_WEIGHTS
            ):
                raise ContractError("backend candidate token-score fields differ")
            fields[rule_id] = {
                field: factor_balanced_candidate_score(
                    {field: candidate[field]}, {field: 1.0}
                )
                for field in RULE_VALUE_WEIGHTS
            }
        result.append({"record_key": str(key), "candidate_field_scores": fields})
    return result
