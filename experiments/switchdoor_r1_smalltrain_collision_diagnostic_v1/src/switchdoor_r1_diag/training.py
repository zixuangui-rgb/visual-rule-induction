"""Fixed-final small-panel training without modifying the completed R1 package."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import switchdoor_r1
import torch
from switchdoor_r1.adapter import AdapterContractError, build_adapter
from switchdoor_r1.features import FeatureStore
from switchdoor_r1.losses import LossContractError
from switchdoor_r1.query_only import prepare_query_only_context
from switchdoor_r1.sources import BoundPredictor, assert_frozen, state_dict_sha256
from switchdoor_r1.training import compute_training_batch_loss

from .config import (
    ADAPTER_SEEDS,
    GRADIENT_CLIP_NORM,
    LEARNING_RATE,
    LINEAGE_SEEDS,
    MILESTONES,
    OPTIMIZER_UPDATES,
    PANEL_SIZES,
    PARENT_CONFIG_SHA256,
    PARENT_GIT_COMMIT,
    PARENT_PROTOCOL_ID,
    PROTOCOL_ID,
    REGISTERED_SCIENTIFIC_CONFIG_SHA256,
    WEIGHT_DECAY,
)
from .contracts import (
    DiagnosticContractError,
    canonical_json_bytes,
    require_sha256,
    sha256_bytes,
    sha256_file,
)

CHECKPOINT_SCHEMA_VERSION = 2
REGISTRY_SCHEMA_VERSION = 1
COMPLETE = "complete"
ALGORITHMIC_FAILURE = "diagnostic_algorithmic_training_failure"
FAILURE_PREDICTION_NONFINITE = "adapter_conditioned_prediction_non_finite"
FAILURE_LOSS_NONFINITE = "r1_loss_non_finite"
FAILURE_GRADIENT_NONFINITE = "adapter_gradients_missing_or_non_finite"
FAILURE_GRADIENT_NORM_NONFINITE = "adapter_gradient_norm_non_finite"
FAILURE_PARAMETERS_NONFINITE = "adapter_parameters_non_finite_after_optimizer_step"
FAILURE_REASONS = frozenset(
    {
        FAILURE_PREDICTION_NONFINITE,
        FAILURE_LOSS_NONFINITE,
        FAILURE_GRADIENT_NONFINITE,
        FAILURE_GRADIENT_NORM_NONFINITE,
        FAILURE_PARAMETERS_NONFINITE,
    }
)
QUERY_ONLY_RECEIPT_FIELDS = frozenset(
    {
        "batch_size",
        "context_shape",
        "context_sha256",
        "zero_vs_nonzero_placeholder_exact",
        "all_history_valid_false",
        "support_transition_count",
    }
)
OPTIMIZER_RECEIPT_FIELDS = frozenset(
    {
        "name",
        "learning_rate",
        "weight_decay",
        "gradient_clip_norm",
        "scheduler",
        "updates",
        "full_panel_every_update",
        "root_exposures_per_selected_root",
        "micro_roots",
    }
)
TRAINING_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "protocol_id",
        "scientific_config_sha256",
        "status",
        "run",
        "run_id",
        "fixed_final",
        "completed_updates",
        "failure_reason",
        "failure_update",
        "optimizer",
        "parent",
        "panel_manifest_sha256",
        "root_ids",
        "root_schedule_sha256",
        "predictor_identity",
        "query_only_receipt",
        "training_source_files",
        "initial_adapter_state_sha256",
        "final_adapter_state_sha256",
        "milestone_adapter_state_sha256",
        "milestone_objectives",
        "gradient_trace",
    }
)


@dataclass(frozen=True, order=True)
class DiagnosticRun:
    panel_size: int
    lineage_seed: int
    adapter_seed: int

    @property
    def run_id(self) -> str:
        return f"roots_{self.panel_size}__lineage_{self.lineage_seed}__adapter_{self.adapter_seed}"


@dataclass(frozen=True)
class DiagnosticTrainingResult:
    checkpoint_path: str
    checkpoint_sha256: str
    receipt: Mapping[str, Any]


PARENT_TRAINING_SOURCE_FILES = (
    "switchdoor_r1/adapter.py",
    "switchdoor_r1/data.py",
    "switchdoor_r1/features.py",
    "switchdoor_r1/losses.py",
    "switchdoor_r1/query_only.py",
    "switchdoor_r1/rule_api.py",
    "switchdoor_r1/sources.py",
    "switchdoor_r1/training.py",
    "switchdoor_r1/vendor/j2_predictor.py",
)


def training_source_receipt() -> dict[str, str]:
    """Freeze the observed training semantics without assuming server paths."""

    diagnostic_root = Path(__file__).resolve().parent
    parent_root = Path(switchdoor_r1.__file__).resolve().parent.parent
    paths: dict[str, Path] = {
        f"switchdoor_r1_diag/{path.name}": path for path in sorted(diagnostic_root.glob("*.py"))
    }
    for label in PARENT_TRAINING_SOURCE_FILES:
        paths[label] = parent_root / label
    if not paths or any(not path.is_file() for path in paths.values()):
        raise DiagnosticContractError("training semantic source set is incomplete")
    return {label: sha256_file(path) for label, path in sorted(paths.items())}


def build_training_plan(
    *,
    panel_sizes: Sequence[int],
    lineage_seeds: Sequence[int],
    adapter_seeds: Sequence[int],
) -> tuple[DiagnosticRun, ...]:
    if tuple(panel_sizes) != (16, 32):
        raise DiagnosticContractError("diagnostic panel sizes must be 16 and 32")
    if len(tuple(lineage_seeds)) != 3 or len(set(lineage_seeds)) != 3:
        raise DiagnosticContractError("diagnostic requires three unique Predictor lineages")
    if len(tuple(adapter_seeds)) != 5 or len(set(adapter_seeds)) != 5:
        raise DiagnosticContractError("diagnostic requires five unique Adapter seeds")
    plan = tuple(
        DiagnosticRun(int(size), int(lineage), int(seed))
        for size in panel_sizes
        for lineage in lineage_seeds
        for seed in adapter_seeds
    )
    if len(plan) != 30 or len(set(plan)) != 30:
        raise DiagnosticContractError("diagnostic training grid must contain 30 unique jobs")
    return plan


def _device(bound_predictor: BoundPredictor) -> torch.device:
    try:
        return next(bound_predictor.model.parameters()).device
    except StopIteration as exc:
        raise DiagnosticContractError("bound Predictor has no parameters") from exc


def _derived_seed(seed: int, namespace: str) -> int:
    payload = f"switchdoor-r1d:{int(seed)}:{namespace}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _update_root_order(run: DiagnosticRun, root_ids: Sequence[str], update: int) -> tuple[str, ...]:
    ordered = sorted(str(value) for value in root_ids)
    if len(ordered) != run.panel_size or len(set(ordered)) != run.panel_size:
        raise DiagnosticContractError("training root panel differs from its registered size")
    random.Random(
        _derived_seed(run.adapter_seed, f"roots-{run.panel_size}-update-{update}")
    ).shuffle(ordered)
    if len(set(ordered)) != run.panel_size:
        raise DiagnosticContractError("a diagnostic update repeats a root")
    return tuple(ordered)


def root_schedule_sha256(run: DiagnosticRun, root_ids: Sequence[str], updates: int) -> str:
    if updates <= 0:
        raise DiagnosticContractError("optimizer update count must be positive")
    payload = {
        "run": asdict(run),
        "updates": updates,
        "full_panel_every_update": True,
        "batches": [list(_update_root_order(run, root_ids, update)) for update in range(updates)],
    }
    return sha256_bytes(canonical_json_bytes(payload))


def _stable_feature_receipt(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result.pop("receipt_path", None)
    if result.get("split") != "train" or result.get("roots") != 4096:
        raise DiagnosticContractError("diagnostic may only use the complete R1 train FeatureStore")
    require_sha256(result.get("receipt_sha256"), label="parent train FeatureStore receipt")
    return result


def _normalized_query_only_receipt(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != QUERY_ONLY_RECEIPT_FIELDS:
        raise DiagnosticContractError(f"{label} query-only receipt fields differ")
    shape = value.get("context_shape")
    if not isinstance(shape, (list, tuple)) or tuple(shape) != (1, 128):
        raise DiagnosticContractError(f"{label} query-only context shape differs")
    if (
        value.get("batch_size") != 1
        or value.get("zero_vs_nonzero_placeholder_exact") is not True
        or value.get("all_history_valid_false") is not True
        or value.get("support_transition_count") != 2
    ):
        raise DiagnosticContractError(f"{label} query-only masking contract differs")
    result = {
        "batch_size": 1,
        "context_shape": [1, 128],
        "context_sha256": require_sha256(
            value.get("context_sha256"),
            label=f"{label} query-only context",
        ),
        "zero_vs_nonzero_placeholder_exact": True,
        "all_history_valid_false": True,
        "support_transition_count": 2,
    }
    return result


def validate_query_only_feature_binding(
    query_only_receipt: Any,
    *,
    feature_receipt: Mapping[str, Any],
    lineage_seed: int,
) -> dict[str, Any]:
    """Bind the runtime singleton h_null to the cached train FeatureStore identity."""

    query = _normalized_query_only_receipt(query_only_receipt, label="runtime")
    h_null = feature_receipt.get("h_null")
    if not isinstance(h_null, Mapping):
        raise DiagnosticContractError("parent train FeatureStore lacks its h_null registry")
    cached = h_null.get(str(lineage_seed))
    if not isinstance(cached, Mapping):
        raise DiagnosticContractError("parent train FeatureStore lacks the run lineage h_null")
    cached_query = _normalized_query_only_receipt(
        {field: cached.get(field) for field in QUERY_ONLY_RECEIPT_FIELDS},
        label="cached",
    )
    if query != cached_query:
        raise DiagnosticContractError("runtime/cached query-only h_null identity differs")
    return query


def _validate_optimizer_receipt(value: Any, *, run: DiagnosticRun) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != OPTIMIZER_RECEIPT_FIELDS:
        raise DiagnosticContractError("diagnostic optimizer receipt fields differ")
    micro_roots = value.get("micro_roots")
    if (
        isinstance(micro_roots, bool)
        or not isinstance(micro_roots, int)
        or micro_roots <= 0
        or any(size % micro_roots for size in PANEL_SIZES)
    ):
        raise DiagnosticContractError("diagnostic optimizer microbatch contract differs")
    expected = {
        "name": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "scheduler": "none",
        "updates": OPTIMIZER_UPDATES,
        "full_panel_every_update": True,
        "root_exposures_per_selected_root": OPTIMIZER_UPDATES,
        "micro_roots": micro_roots,
    }
    if dict(value) != expected or run.panel_size % micro_roots:
        raise DiagnosticContractError("diagnostic optimizer/exposure contract differs")
    return expected


def _validate_parent_and_feature_binding(
    value: Any,
    *,
    run: DiagnosticRun,
    predictor_identity: Mapping[str, Any],
    query_only_receipt: Any,
) -> dict[str, Any]:
    expected_parent_fields = {
        "protocol_id",
        "scientific_config_sha256",
        "git_commit",
        "confirmation_report_sha256",
        "train_feature_cache_receipt",
    }
    if not isinstance(value, Mapping) or set(value) != expected_parent_fields:
        raise DiagnosticContractError("diagnostic checkpoint parent receipt fields differ")
    if (
        value.get("protocol_id") != PARENT_PROTOCOL_ID
        or value.get("scientific_config_sha256") != PARENT_CONFIG_SHA256
        or value.get("git_commit") != PARENT_GIT_COMMIT
    ):
        raise DiagnosticContractError("diagnostic checkpoint parent revision differs")
    require_sha256(value.get("confirmation_report_sha256"), label="parent result")
    feature = value.get("train_feature_cache_receipt")
    if not isinstance(feature, Mapping):
        raise DiagnosticContractError("diagnostic checkpoint lacks its train FeatureStore")
    stable_feature = _stable_feature_receipt(feature)
    if (
        stable_feature.get("protocol_id") != PARENT_PROTOCOL_ID
        or stable_feature.get("scientific_config_sha256") != PARENT_CONFIG_SHA256
    ):
        raise DiagnosticContractError("checkpoint train FeatureStore revision differs")
    sources = stable_feature.get("source_identities")
    predictors = sources.get("predictors") if isinstance(sources, Mapping) else None
    cached_predictor = (
        predictors.get(str(run.lineage_seed)) if isinstance(predictors, Mapping) else None
    )
    if not isinstance(cached_predictor, Mapping) or dict(cached_predictor) != dict(
        predictor_identity
    ):
        raise DiagnosticContractError("checkpoint Predictor/FeatureStore identity differs")
    validate_query_only_feature_binding(
        query_only_receipt,
        feature_receipt=stable_feature,
        lineage_seed=run.lineage_seed,
    )
    return dict(value)


def _require_git_commit(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 40
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise DiagnosticContractError(f"{label} must be a lowercase 40-character Git commit")
    return value


def _parameters_finite(module: torch.nn.Module) -> bool:
    return all(bool(torch.isfinite(parameter).all()) for parameter in module.parameters())


def _validate_numeric_traces(receipt: Mapping[str, Any], *, completed_updates: int) -> None:
    gradients = receipt.get("gradient_trace")
    objectives = receipt.get("milestone_objectives")
    if not isinstance(gradients, list) or not isinstance(objectives, list):
        raise DiagnosticContractError("diagnostic numeric traces are missing")
    if len(gradients) != completed_updates or [
        row.get("update") if isinstance(row, Mapping) else None for row in gradients
    ] != list(range(1, completed_updates + 1)):
        raise DiagnosticContractError("diagnostic per-update gradient trace differs")
    for row in gradients:
        if not isinstance(row, Mapping) or set(row) != {
            "update",
            "full_panel_training_loss",
            "absolute",
            "counterfactual",
            "neutral_pair",
            "neutral_base",
            "gradient_norm_before_clip",
        }:
            raise DiagnosticContractError("diagnostic gradient trace row differs")
        for field in (
            "full_panel_training_loss",
            "absolute",
            "counterfactual",
            "neutral_pair",
            "neutral_base",
            "gradient_norm_before_clip",
        ):
            value = row.get(field)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise DiagnosticContractError("diagnostic gradient trace is non-finite")
    expected_objective_updates = [
        update for update in (0, 128, 512, 1024, 2048) if update <= completed_updates
    ]
    failure_update = receipt.get("failure_update")
    if failure_update in expected_objective_updates and failure_update == completed_updates:
        expected_objective_updates.remove(failure_update)
    if [
        row.get("update") if isinstance(row, Mapping) else None for row in objectives
    ] != expected_objective_updates:
        raise DiagnosticContractError("diagnostic milestone objective trace differs")
    for row in objectives:
        if not isinstance(row, Mapping) or set(row) != {
            "update",
            "total",
            "absolute",
            "counterfactual",
            "neutral_pair",
            "neutral_base",
        }:
            raise DiagnosticContractError("diagnostic milestone objective row differs")
        for field in ("total", "absolute", "counterfactual", "neutral_pair", "neutral_base"):
            value = row.get(field)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise DiagnosticContractError("diagnostic milestone objective is non-finite")


def _gradients_finite(module: torch.nn.Module) -> bool:
    parameters = tuple(module.parameters())
    return bool(parameters) and all(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        for parameter in parameters
    )


def _clone_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    if not _parameters_finite(module):
        raise DiagnosticContractError("cannot snapshot non-finite Adapter parameters")
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _state_mapping_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    if not state:
        raise DiagnosticContractError("Adapter state mapping is empty")
    for name, value in sorted(state.items()):
        if not isinstance(value, torch.Tensor) or not bool(torch.isfinite(value).all()):
            raise DiagnosticContractError("Adapter state mapping is non-finite")
        tensor = value.detach().cpu().contiguous()
        header = json.dumps(
            {"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        payload = tensor.view(torch.uint8).numpy().tobytes()
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _objective(
    *,
    bound_predictor: BoundPredictor,
    adapter: torch.nn.Module,
    h_null: torch.Tensor,
    store: FeatureStore,
    root_ids: Sequence[str],
    micro_roots: int,
) -> dict[str, float]:
    predictor = bound_predictor.model
    aggregate = {
        "total": 0.0,
        "absolute": 0.0,
        "counterfactual": 0.0,
        "neutral_pair": 0.0,
        "neutral_base": 0.0,
    }
    device = _device(bound_predictor)
    ordered = tuple(sorted(str(value) for value in root_ids))
    with torch.no_grad():
        for start in range(0, len(ordered), micro_roots):
            roots = ordered[start : start + micro_roots]
            terms = compute_training_batch_loss(
                predictor=predictor,
                adapter=adapter,
                h_null_singleton=h_null,
                residual_scale=bound_predictor.residual_scale,
                batch=store.batch(roots, lineage_seed=bound_predictor.identity.seed).to(device),
                arm="correct",
                shuffled_schedule=None,
                expected_root_ids=roots,
            )
            weight = len(roots) / len(ordered)
            values = terms.detached()
            for key in aggregate:
                aggregate[key] += float(values[key]) * weight
    if not all(math.isfinite(value) for value in aggregate.values()):
        raise DiagnosticContractError("diagnostic objective is non-finite")
    return aggregate


def _save_checkpoint(
    path: str | Path,
    *,
    adapter: torch.nn.Module,
    milestone_states: Mapping[int, Mapping[str, torch.Tensor]],
    receipt: Mapping[str, Any],
) -> tuple[Path, str]:
    target = Path(path).expanduser().resolve()
    if target.exists():
        raise DiagnosticContractError(f"diagnostic terminal checkpoint already exists: {target}")
    if not _parameters_finite(adapter):
        raise DiagnosticContractError("diagnostic checkpoint Adapter is non-finite")
    if receipt.get("final_adapter_state_sha256") != state_dict_sha256(adapter):
        raise DiagnosticContractError("diagnostic receipt/Adapter state differs")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    if temporary.exists():
        raise DiagnosticContractError(f"diagnostic checkpoint temporary exists: {temporary}")
    torch.save(
        {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "adapter_state_dict": {
                key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()
            },
            "milestone_adapter_state_dicts": {
                str(update): {key: value.detach().cpu().clone() for key, value in state.items()}
                for update, state in sorted(milestone_states.items())
            },
            "receipt": dict(receipt),
        },
        temporary,
    )
    temporary.replace(target)
    return target, sha256_file(target)


def train_diagnostic_job(
    *,
    protocol_id: str,
    scientific_config_sha256: str,
    parent_protocol_id: str,
    parent_config_sha256: str,
    parent_commit: str,
    parent_result_sha256: str,
    panel_manifest_sha256: str,
    run: DiagnosticRun,
    root_ids: Sequence[str],
    bound_predictor: BoundPredictor,
    store: FeatureStore,
    checkpoint_path: str | Path,
    updates: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip_norm: float,
    milestones: Sequence[int],
    micro_roots: int,
) -> DiagnosticTrainingResult:
    """Train one independent zero-init correct-rule job to its fixed final update."""

    if (
        protocol_id != PROTOCOL_ID
        or parent_protocol_id != PARENT_PROTOCOL_ID
        or scientific_config_sha256 != REGISTERED_SCIENTIFIC_CONFIG_SHA256
        or parent_config_sha256 != PARENT_CONFIG_SHA256
        or parent_commit != PARENT_GIT_COMMIT
    ):
        raise DiagnosticContractError("diagnostic or parent registered revision differs")
    for label, value in (
        ("diagnostic config", scientific_config_sha256),
        ("parent config", parent_config_sha256),
        ("parent result", parent_result_sha256),
        ("panel manifest", panel_manifest_sha256),
    ):
        require_sha256(value, label=label)
    _require_git_commit(parent_commit, label="parent commit")
    if (
        run.panel_size not in PANEL_SIZES
        or run.lineage_seed not in LINEAGE_SEEDS
        or run.adapter_seed not in ADAPTER_SEEDS
        or run.lineage_seed != bound_predictor.identity.seed
    ):
        raise DiagnosticContractError("diagnostic run/Predictor lineage differs")
    if len(root_ids) != run.panel_size or len(set(root_ids)) != run.panel_size:
        raise DiagnosticContractError("diagnostic run root denominator differs")
    if updates != 2048 or tuple(milestones) != (0, 128, 512, 1024, 2048):
        raise DiagnosticContractError("diagnostic fixed-final schedule differs")
    if learning_rate != 1.0e-3 or weight_decay != 0.0 or gradient_clip_norm != 1.0:
        raise DiagnosticContractError("diagnostic optimizer recipe differs")
    if micro_roots <= 0 or run.panel_size % micro_roots:
        raise DiagnosticContractError("micro_roots must divide both the selected panel size")

    feature_receipt = _stable_feature_receipt(store.receipt)
    device = _device(bound_predictor)
    predictor = bound_predictor.model
    predictor_state = bound_predictor.identity.state_sha256
    assert_frozen(predictor, expected_state_sha256=predictor_state)
    adapter = build_adapter(run.adapter_seed, device=device).train()
    initial_state = state_dict_sha256(adapter)
    milestone_states: dict[int, dict[str, torch.Tensor]] = {0: _clone_state(adapter)}
    h_null, query_receipt = prepare_query_only_context(predictor, batch_size=1)
    validate_query_only_feature_binding(
        query_receipt.to_dict(),
        feature_receipt=feature_receipt,
        lineage_seed=run.lineage_seed,
    )
    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    schedule_sha = root_schedule_sha256(run, root_ids, updates)
    milestone_rows: list[dict[str, Any]] = []
    gradient_rows: list[dict[str, float | int]] = []

    def finish(
        *,
        status: str,
        completed_updates: int,
        failure_reason: str | None,
        failure_update: int | None,
    ) -> DiagnosticTrainingResult:
        assert_frozen(predictor, expected_state_sha256=predictor_state)
        final_state = state_dict_sha256(adapter)
        receipt: dict[str, Any] = {
            "schema_version": 1,
            "protocol_id": protocol_id,
            "scientific_config_sha256": scientific_config_sha256,
            "status": status,
            "run": asdict(run),
            "run_id": run.run_id,
            "fixed_final": status == COMPLETE,
            "completed_updates": completed_updates,
            "failure_reason": failure_reason,
            "failure_update": failure_update,
            "optimizer": {
                "name": "AdamW",
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "gradient_clip_norm": gradient_clip_norm,
                "scheduler": "none",
                "updates": updates,
                "full_panel_every_update": True,
                "root_exposures_per_selected_root": updates,
                "micro_roots": micro_roots,
            },
            "parent": {
                "protocol_id": parent_protocol_id,
                "scientific_config_sha256": parent_config_sha256,
                "git_commit": parent_commit,
                "confirmation_report_sha256": parent_result_sha256,
                "train_feature_cache_receipt": feature_receipt,
            },
            "panel_manifest_sha256": panel_manifest_sha256,
            "root_ids": sorted(str(value) for value in root_ids),
            "root_schedule_sha256": schedule_sha,
            "predictor_identity": bound_predictor.identity.to_dict(),
            "query_only_receipt": query_receipt.to_dict(),
            "training_source_files": training_source_receipt(),
            "initial_adapter_state_sha256": initial_state,
            "final_adapter_state_sha256": final_state,
            "milestone_adapter_state_sha256": {
                str(update): _state_mapping_sha256(state)
                for update, state in sorted(milestone_states.items())
            },
            "milestone_objectives": milestone_rows,
            "gradient_trace": gradient_rows,
        }
        saved, digest = _save_checkpoint(
            checkpoint_path,
            adapter=adapter,
            milestone_states=milestone_states,
            receipt=receipt,
        )
        return DiagnosticTrainingResult(str(saved), digest, receipt)

    try:
        milestone_rows.append(
            {
                "update": 0,
                **_objective(
                    bound_predictor=bound_predictor,
                    adapter=adapter,
                    h_null=h_null,
                    store=store,
                    root_ids=root_ids,
                    micro_roots=micro_roots,
                ),
            }
        )
    except AdapterContractError as exc:
        if "non-finite" not in str(exc):
            raise
        return finish(
            status=ALGORITHMIC_FAILURE,
            completed_updates=0,
            failure_reason=FAILURE_PREDICTION_NONFINITE,
            failure_update=0,
        )
    except LossContractError as exc:
        if "non-finite" not in str(exc):
            raise
        return finish(
            status=ALGORITHMIC_FAILURE,
            completed_updates=0,
            failure_reason=FAILURE_LOSS_NONFINITE,
            failure_update=0,
        )
    except DiagnosticContractError as exc:
        if "objective is non-finite" not in str(exc):
            raise
        return finish(
            status=ALGORITHMIC_FAILURE,
            completed_updates=0,
            failure_reason=FAILURE_LOSS_NONFINITE,
            failure_update=0,
        )

    for update in range(1, updates + 1):
        optimizer.zero_grad(set_to_none=True)
        ordered = _update_root_order(run, root_ids, update - 1)
        finite_state_before_step = _clone_state(adapter)
        aggregate_gradient_terms = {
            "total": 0.0,
            "absolute": 0.0,
            "counterfactual": 0.0,
            "neutral_pair": 0.0,
            "neutral_base": 0.0,
        }
        try:
            for start in range(0, run.panel_size, micro_roots):
                roots = ordered[start : start + micro_roots]
                terms = compute_training_batch_loss(
                    predictor=predictor,
                    adapter=adapter,
                    h_null_singleton=h_null,
                    residual_scale=bound_predictor.residual_scale,
                    batch=store.batch(roots, lineage_seed=run.lineage_seed).to(device),
                    arm="correct",
                    shuffled_schedule=None,
                    expected_root_ids=roots,
                )
                if not bool(torch.isfinite(terms.total)):
                    return finish(
                        status=ALGORITHMIC_FAILURE,
                        completed_updates=update - 1,
                        failure_reason=FAILURE_LOSS_NONFINITE,
                        failure_update=update,
                    )
                fraction = len(roots) / run.panel_size
                (terms.total * fraction).backward()
                detached_terms = terms.detached()
                for key in aggregate_gradient_terms:
                    aggregate_gradient_terms[key] += float(detached_terms[key]) * fraction
        except AdapterContractError as exc:
            if "non-finite" not in str(exc):
                raise
            return finish(
                status=ALGORITHMIC_FAILURE,
                completed_updates=update - 1,
                failure_reason=FAILURE_PREDICTION_NONFINITE,
                failure_update=update,
            )
        except LossContractError as exc:
            if "non-finite" not in str(exc):
                raise
            return finish(
                status=ALGORITHMIC_FAILURE,
                completed_updates=update - 1,
                failure_reason=FAILURE_LOSS_NONFINITE,
                failure_update=update,
            )
        if not _gradients_finite(adapter):
            return finish(
                status=ALGORITHMIC_FAILURE,
                completed_updates=update - 1,
                failure_reason=FAILURE_GRADIENT_NONFINITE,
                failure_update=update,
            )
        gradient_norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), gradient_clip_norm)
        if not bool(torch.isfinite(gradient_norm)):
            return finish(
                status=ALGORITHMIC_FAILURE,
                completed_updates=update - 1,
                failure_reason=FAILURE_GRADIENT_NORM_NONFINITE,
                failure_update=update,
            )
        optimizer.step()
        if not _parameters_finite(adapter):
            incompatible = adapter.load_state_dict(finite_state_before_step, strict=True)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise DiagnosticContractError("failed Adapter recovery did not strict-load")
            return finish(
                status=ALGORITHMIC_FAILURE,
                completed_updates=update - 1,
                failure_reason=FAILURE_PARAMETERS_NONFINITE,
                failure_update=update,
            )
        gradient_rows.append(
            {
                "update": update,
                "full_panel_training_loss": aggregate_gradient_terms["total"],
                "absolute": aggregate_gradient_terms["absolute"],
                "counterfactual": aggregate_gradient_terms["counterfactual"],
                "neutral_pair": aggregate_gradient_terms["neutral_pair"],
                "neutral_base": aggregate_gradient_terms["neutral_base"],
                "gradient_norm_before_clip": float(gradient_norm.detach().cpu()),
            }
        )
        if update in set(milestones[1:]):
            milestone_states[update] = _clone_state(adapter)
            try:
                milestone_rows.append(
                    {
                        "update": update,
                        **_objective(
                            bound_predictor=bound_predictor,
                            adapter=adapter,
                            h_null=h_null,
                            store=store,
                            root_ids=root_ids,
                            micro_roots=micro_roots,
                        ),
                    }
                )
            except (AdapterContractError, LossContractError, DiagnosticContractError) as exc:
                if "non-finite" not in str(exc):
                    raise
                incompatible = adapter.load_state_dict(finite_state_before_step, strict=True)
                if incompatible.missing_keys or incompatible.unexpected_keys:
                    raise DiagnosticContractError(
                        "milestone-failure Adapter recovery did not strict-load"
                    )
                milestone_states.pop(update, None)
                gradient_rows.pop()
                failure_reason = (
                    FAILURE_PREDICTION_NONFINITE
                    if isinstance(exc, AdapterContractError)
                    else FAILURE_LOSS_NONFINITE
                )
                return finish(
                    status=ALGORITHMIC_FAILURE,
                    completed_updates=update - 1,
                    failure_reason=failure_reason,
                    failure_update=update,
                )

    if [row["update"] for row in milestone_rows] != list(milestones):
        raise DiagnosticContractError("diagnostic milestone grid differs")
    return finish(
        status=COMPLETE,
        completed_updates=updates,
        failure_reason=None,
        failure_update=None,
    )


def load_diagnostic_checkpoint(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    device: str | torch.device = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any], str]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise DiagnosticContractError(f"diagnostic checkpoint is missing: {source}")
    digest = sha256_file(source)
    if expected_sha256 is not None and digest != expected_sha256:
        raise DiagnosticContractError("diagnostic checkpoint SHA-256 differs")
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or set(payload) != {
        "schema_version",
        "adapter_state_dict",
        "milestone_adapter_state_dicts",
        "receipt",
    }:
        raise DiagnosticContractError("diagnostic checkpoint fields differ")
    if payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise DiagnosticContractError("diagnostic checkpoint schema differs")
    receipt = payload["receipt"]
    if not isinstance(receipt, Mapping) or set(receipt) != TRAINING_RECEIPT_FIELDS:
        raise DiagnosticContractError("diagnostic checkpoint receipt fields differ")
    if (
        receipt.get("schema_version") != 1
        or receipt.get("protocol_id") != PROTOCOL_ID
        or receipt.get("scientific_config_sha256") != REGISTERED_SCIENTIFIC_CONFIG_SHA256
    ):
        raise DiagnosticContractError("diagnostic checkpoint registered revision differs")
    run_payload = receipt.get("run")
    if not isinstance(run_payload, Mapping) or set(run_payload) != {
        "panel_size",
        "lineage_seed",
        "adapter_seed",
    }:
        raise DiagnosticContractError("diagnostic checkpoint run is invalid")
    values = tuple(
        run_payload.get(field) for field in ("panel_size", "lineage_seed", "adapter_seed")
    )
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise DiagnosticContractError("diagnostic checkpoint run values are invalid")
    run = DiagnosticRun(*values)
    if (
        run.panel_size not in PANEL_SIZES
        or run.lineage_seed not in LINEAGE_SEEDS
        or run.adapter_seed not in ADAPTER_SEEDS
        or receipt.get("run_id") != run.run_id
    ):
        raise DiagnosticContractError("diagnostic checkpoint run ID differs")
    require_sha256(receipt.get("panel_manifest_sha256"), label="diagnostic panel manifest")
    root_ids = receipt.get("root_ids")
    if (
        not isinstance(root_ids, list)
        or len(root_ids) != run.panel_size
        or len(set(root_ids)) != run.panel_size
        or root_ids != sorted(root_ids)
        or not all(isinstance(value, str) and value for value in root_ids)
    ):
        raise DiagnosticContractError("diagnostic checkpoint root panel differs")
    _validate_optimizer_receipt(receipt.get("optimizer"), run=run)
    if receipt.get("root_schedule_sha256") != root_schedule_sha256(
        run,
        root_ids,
        OPTIMIZER_UPDATES,
    ):
        raise DiagnosticContractError("diagnostic checkpoint root exposure schedule differs")
    predictor_identity = receipt.get("predictor_identity")
    if not isinstance(predictor_identity, Mapping) or set(predictor_identity) != {
        "source_type",
        "seed",
        "checkpoint_sha256",
        "state_sha256",
        "parameter_count",
        "metadata",
    }:
        raise DiagnosticContractError("diagnostic checkpoint Predictor identity fields differ")
    parameter_count = predictor_identity.get("parameter_count")
    if (
        predictor_identity.get("source_type") != "j2f_predictor"
        or predictor_identity.get("seed") != run.lineage_seed
        or isinstance(parameter_count, bool)
        or not isinstance(parameter_count, int)
        or parameter_count <= 0
        or not isinstance(predictor_identity.get("metadata"), Mapping)
    ):
        raise DiagnosticContractError("diagnostic checkpoint Predictor identity differs")
    require_sha256(predictor_identity.get("checkpoint_sha256"), label="Predictor checkpoint")
    require_sha256(predictor_identity.get("state_sha256"), label="Predictor state")
    _validate_parent_and_feature_binding(
        receipt.get("parent"),
        run=run,
        predictor_identity=predictor_identity,
        query_only_receipt=receipt.get("query_only_receipt"),
    )
    status = receipt.get("status")
    if status == COMPLETE:
        valid = (
            receipt.get("fixed_final") is True
            and receipt.get("completed_updates") == OPTIMIZER_UPDATES
            and receipt.get("failure_reason") is None
            and receipt.get("failure_update") is None
        )
    elif status == ALGORITHMIC_FAILURE:
        completed = receipt.get("completed_updates")
        failure_update = receipt.get("failure_update")
        valid = (
            receipt.get("fixed_final") is False
            and isinstance(completed, int)
            and not isinstance(completed, bool)
            and 0 <= completed < OPTIMIZER_UPDATES
            and receipt.get("failure_reason") in FAILURE_REASONS
            and (failure_update == completed + 1 or (completed == 0 and failure_update == 0))
        )
    else:
        valid = False
    if not valid:
        raise DiagnosticContractError("diagnostic training outcome receipt differs")
    _validate_numeric_traces(receipt, completed_updates=int(receipt["completed_updates"]))
    if receipt.get("training_source_files") != training_source_receipt():
        raise DiagnosticContractError("diagnostic training semantic sources changed")
    adapter = build_adapter(run.adapter_seed, device=device)
    expected_initial_state = state_dict_sha256(adapter)
    if receipt.get("initial_adapter_state_sha256") != expected_initial_state:
        raise DiagnosticContractError("diagnostic Adapter did not use the registered fresh seed")
    state = payload["adapter_state_dict"]
    if not isinstance(state, Mapping):
        raise DiagnosticContractError("diagnostic Adapter state is invalid")
    incompatible = adapter.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise DiagnosticContractError("diagnostic Adapter did not strict-load")
    if not _parameters_finite(adapter):
        raise DiagnosticContractError("loaded diagnostic Adapter is non-finite")
    if receipt.get("final_adapter_state_sha256") != state_dict_sha256(adapter):
        raise DiagnosticContractError("loaded diagnostic Adapter identity differs")
    milestone_states = payload.get("milestone_adapter_state_dicts")
    milestone_hashes = receipt.get("milestone_adapter_state_sha256")
    if not isinstance(milestone_states, Mapping) or not isinstance(milestone_hashes, Mapping):
        raise DiagnosticContractError("diagnostic milestone Adapter states are invalid")
    expected_milestones = set(MILESTONES)
    try:
        observed_milestones = {int(value) for value in milestone_states}
    except (TypeError, ValueError) as exc:
        raise DiagnosticContractError("diagnostic milestone keys are invalid") from exc
    allowed = {value for value in expected_milestones if value <= int(receipt["completed_updates"])}
    if status == COMPLETE:
        allowed = expected_milestones
    if observed_milestones != allowed or set(milestone_hashes) != {str(value) for value in allowed}:
        raise DiagnosticContractError("diagnostic milestone Adapter grid differs")
    for update in sorted(allowed):
        milestone_state = milestone_states[str(update)]
        if not isinstance(milestone_state, Mapping):
            raise DiagnosticContractError("diagnostic milestone Adapter state is invalid")
        if milestone_hashes[str(update)] != _state_mapping_sha256(milestone_state):
            raise DiagnosticContractError("diagnostic milestone Adapter identity differs")
    if milestone_hashes["0"] != receipt.get("initial_adapter_state_sha256"):
        raise DiagnosticContractError("diagnostic initial/milestone state differs")
    if status == COMPLETE and milestone_hashes["2048"] != receipt.get("final_adapter_state_sha256"):
        raise DiagnosticContractError("diagnostic fixed-final/milestone state differs")
    adapter.eval()
    return adapter, dict(receipt), digest


def load_diagnostic_milestone_adapters(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    device: str | torch.device = "cpu",
) -> tuple[dict[int, torch.nn.Module], dict[str, Any], str]:
    """Strict-load every registered finite milestone for descriptive fit tracing."""

    _final, receipt, digest = load_diagnostic_checkpoint(
        path,
        expected_sha256=expected_sha256,
        device=device,
    )
    payload = torch.load(Path(path).expanduser().resolve(), map_location="cpu", weights_only=True)
    states = payload["milestone_adapter_state_dicts"]
    run = DiagnosticRun(**{key: int(value) for key, value in receipt["run"].items()})
    result: dict[int, torch.nn.Module] = {}
    for raw_update, state in states.items():
        update = int(raw_update)
        adapter = build_adapter(run.adapter_seed, device=device)
        incompatible = adapter.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise DiagnosticContractError("milestone Adapter did not strict-load")
        adapter.eval()
        result[update] = adapter
    return dict(sorted(result.items())), receipt, digest


def freeze_checkpoint_registry(
    *,
    checkpoint_paths: Sequence[str | Path],
    expected_plan: Sequence[DiagnosticRun],
    output_path: str | Path,
) -> tuple[dict[str, Any], str]:
    expected = {run.run_id: run for run in expected_plan}
    if len(expected) != 30 or len(checkpoint_paths) != 30:
        raise DiagnosticContractError("diagnostic registry requires all 30 outcomes")
    entries: dict[str, dict[str, Any]] = {}
    receipts: dict[str, dict[str, Any]] = {}
    for path in checkpoint_paths:
        _adapter, receipt, digest = load_diagnostic_checkpoint(path)
        run_id = str(receipt["run_id"])
        if run_id not in expected or run_id in entries:
            raise DiagnosticContractError("diagnostic registry run grid differs")
        if receipt["run"] != asdict(expected[run_id]):
            raise DiagnosticContractError("diagnostic registry run payload differs")
        entries[run_id] = {
            "run": dict(receipt["run"]),
            "status": receipt["status"],
            "fixed_final": receipt["fixed_final"],
            "completed_updates": receipt["completed_updates"],
            "failure_reason": receipt["failure_reason"],
            "failure_update": receipt["failure_update"],
            "checkpoint_path": str(Path(path).expanduser().resolve()),
            "checkpoint_sha256": digest,
            "initial_adapter_state_sha256": receipt["initial_adapter_state_sha256"],
            "final_adapter_state_sha256": receipt["final_adapter_state_sha256"],
            "root_schedule_sha256": receipt["root_schedule_sha256"],
            "root_ids": list(receipt["root_ids"]),
            "predictor_identity": dict(receipt["predictor_identity"]),
        }
        receipts[run_id] = receipt
    if set(entries) != set(expected):
        raise DiagnosticContractError("diagnostic registry is missing registered runs")
    invariant_fields = (
        "protocol_id",
        "scientific_config_sha256",
        "panel_manifest_sha256",
    )
    for field in invariant_fields:
        if len({receipt[field] for receipt in receipts.values()}) != 1:
            raise DiagnosticContractError(f"diagnostic runs disagree at {field}")
    if len({canonical_json_bytes(receipt["parent"]) for receipt in receipts.values()}) != 1:
        raise DiagnosticContractError("diagnostic runs use different parent artifacts")
    if (
        len(
            {
                canonical_json_bytes(receipt["training_source_files"])
                for receipt in receipts.values()
            }
        )
        != 1
    ):
        raise DiagnosticContractError("diagnostic runs use different source revisions")
    roots_by_size: dict[int, set[tuple[str, ...]]] = {16: set(), 32: set()}
    for receipt in receipts.values():
        size = int(receipt["run"]["panel_size"])
        root_ids = tuple(sorted(str(value) for value in receipt["root_ids"]))
        if len(root_ids) != size or len(set(root_ids)) != size:
            raise DiagnosticContractError("diagnostic registry root denominator differs")
        roots_by_size[size].add(root_ids)
    if any(len(values) != 1 for values in roots_by_size.values()):
        raise DiagnosticContractError("diagnostic runs use different roots within a tier")
    roots_16 = set(next(iter(roots_by_size[16])))
    roots_32 = set(next(iter(roots_by_size[32])))
    if not roots_16 < roots_32:
        raise DiagnosticContractError("diagnostic registry lost the nested 16/32 panels")
    for lineage in sorted({run.lineage_seed for run in expected.values()}):
        identities = {
            canonical_json_bytes(receipt["predictor_identity"])
            for receipt in receipts.values()
            if int(receipt["run"]["lineage_seed"]) == lineage
        }
        if len(identities) != 1:
            raise DiagnosticContractError("diagnostic lineage Predictor identity drifted")
    for lineage in sorted({run.lineage_seed for run in expected.values()}):
        for seed in sorted({run.adapter_seed for run in expected.values()}):
            paired = [
                receipts[run.run_id]
                for run in expected.values()
                if run.lineage_seed == lineage and run.adapter_seed == seed
            ]
            if (
                len(paired) != 2
                or len({row["initial_adapter_state_sha256"] for row in paired}) != 1
            ):
                raise DiagnosticContractError("16/32 paired runs do not share initialization")
    failures = sorted(
        run_id for run_id, entry in entries.items() if entry["status"] == ALGORITHMIC_FAILURE
    )
    first = next(iter(receipts.values()))
    registry = {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "protocol_id": first["protocol_id"],
        "status": "collection_complete",
        "scientific_config_sha256": first["scientific_config_sha256"],
        "panel_manifest_sha256": first["panel_manifest_sha256"],
        "parent": first["parent"],
        "training_source_files": first["training_source_files"],
        "panel_root_ids": {
            "16": sorted(roots_16),
            "32": sorted(roots_32),
        },
        "registered_run_count": 30,
        "complete_run_count": 30 - len(failures),
        "algorithmic_failure_count": len(failures),
        "algorithmic_failure_run_ids": failures,
        "entries": dict(sorted(entries.items())),
    }
    target = Path(output_path).expanduser().resolve()
    if target.exists():
        raise DiagnosticContractError(f"diagnostic checkpoint registry exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(registry, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)
    return registry, sha256_file(target)


def load_checkpoint_registry(
    path: str | Path,
    *,
    expected_plan: Sequence[DiagnosticRun],
    verify_checkpoints: bool = True,
) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise DiagnosticContractError("diagnostic checkpoint registry is missing")
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DiagnosticContractError("diagnostic checkpoint registry is invalid") from exc
    if not isinstance(value, dict) or value.get("schema_version") != REGISTRY_SCHEMA_VERSION:
        raise DiagnosticContractError("diagnostic checkpoint registry schema differs")
    expected = {run.run_id: run for run in expected_plan}
    entries = value.get("entries")
    if (
        value.get("status") != "collection_complete"
        or value.get("registered_run_count") != 30
        or not isinstance(entries, Mapping)
        or set(entries) != set(expected)
    ):
        raise DiagnosticContractError("diagnostic checkpoint registry grid differs")
    if value.get("training_source_files") != training_source_receipt():
        raise DiagnosticContractError("diagnostic registry source revision changed")
    panel_root_ids = value.get("panel_root_ids")
    if not isinstance(panel_root_ids, Mapping):
        raise DiagnosticContractError("diagnostic registry panel roots are missing")
    roots_16 = panel_root_ids.get("16")
    roots_32 = panel_root_ids.get("32")
    if (
        not isinstance(roots_16, list)
        or not isinstance(roots_32, list)
        or len(roots_16) != 16
        or len(roots_32) != 32
        or not set(roots_16) < set(roots_32)
    ):
        raise DiagnosticContractError("diagnostic registry nested root panels differ")
    failures: list[str] = []
    for run_id, run in expected.items():
        entry = entries[run_id]
        if not isinstance(entry, Mapping) or entry.get("run") != asdict(run):
            raise DiagnosticContractError("diagnostic registry entry differs")
        expected_roots = panel_root_ids[str(run.panel_size)]
        if entry.get("root_ids") != expected_roots:
            raise DiagnosticContractError("diagnostic registry entry root panel differs")
        if entry.get("status") == ALGORITHMIC_FAILURE:
            failures.append(run_id)
        if verify_checkpoints:
            _adapter, receipt, digest = load_diagnostic_checkpoint(
                entry.get("checkpoint_path"),
                expected_sha256=entry.get("checkpoint_sha256"),
            )
            if digest != entry.get("checkpoint_sha256") or receipt.get("run_id") != run_id:
                raise DiagnosticContractError("diagnostic registry/checkpoint differs")
            if receipt.get("scientific_config_sha256") != value.get("scientific_config_sha256"):
                raise DiagnosticContractError("diagnostic registry/checkpoint config differs")
            if (
                receipt.get("parent") != value.get("parent")
                or receipt.get("panel_manifest_sha256") != value.get("panel_manifest_sha256")
                or receipt.get("training_source_files") != value.get("training_source_files")
                or receipt.get("root_ids") != expected_roots
                or receipt.get("predictor_identity") != entry.get("predictor_identity")
            ):
                raise DiagnosticContractError("diagnostic registry/checkpoint provenance differs")
    failures.sort()
    if (
        value.get("algorithmic_failure_run_ids") != failures
        or value.get("algorithmic_failure_count") != len(failures)
        or value.get("complete_run_count") != 30 - len(failures)
    ):
        raise DiagnosticContractError("diagnostic registry outcome summary differs")
    value["registry_path"] = str(source)
    value["registry_sha256"] = sha256_file(source)
    return value
