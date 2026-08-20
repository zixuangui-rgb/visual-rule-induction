"""Strict parent-R1 binding and train-only runtime firewall for R1D."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from switchdoor_r1.config import (
    load_config as load_parent_config,
)
from switchdoor_r1.config import (
    scientific_config_sha256 as parent_config_sha256,
)
from switchdoor_r1.data import load_context_rows, load_root_manifest
from switchdoor_r1.evaluation import load_neutral_tau
from switchdoor_r1.features import FeatureStore
from switchdoor_r1.query_only import prepare_query_only_context
from switchdoor_r1.sources import (
    BoundPredictor,
    BoundProbe,
    BoundRuntimeSources,
    bind_predictor,
    bind_runtime_sources,
)
from switchdoor_r1.training import load_freeze_registry

from .config import (
    LINEAGE_SEEDS,
    PARENT_CONFIG_SHA256,
    PARENT_GIT_COMMIT,
    PARENT_PROTOCOL_ID,
    load_runtime_config,
    validate_parent_result_report,
)
from .contracts import (
    DiagnosticContractError,
    canonical_json_bytes,
    read_json,
    sha256_bytes,
    sha256_file,
)
from .training import validate_query_only_feature_binding


@dataclass(frozen=True)
class BoundDiagnosticRuntime:
    runtime: Mapping[str, Any]
    parent_root: Path
    output_root: Path
    parent_config: Mapping[str, Any]
    parent_report: Mapping[str, Any]
    parent_report_sha256: str
    parent_registry: Mapping[str, Any]
    parent_registry_sha256: str
    store: FeatureStore
    train_roots: tuple[Mapping[str, Any], ...]
    train_context_rows: tuple[Mapping[str, Any], ...]
    predictors: Mapping[int, BoundPredictor]
    probes: Mapping[int, BoundProbe]
    neutral_tau: float
    neutral_tau_receipt: Mapping[str, Any]
    binding_receipt: Mapping[str, Any]


def _stable_feature_receipt(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result.pop("receipt_path", None)
    return result


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _predictor_identities(predictors: Mapping[int, BoundPredictor]) -> dict[str, Any]:
    return {str(seed): bound.identity.to_dict() for seed, bound in sorted(predictors.items())}


def bind_diagnostic_runtime(
    runtime_path: str | Path,
    *,
    create_output: bool = True,
) -> BoundDiagnosticRuntime:
    """Bind only the parent train split and all frozen scientific identities."""

    runtime = load_runtime_config(runtime_path)
    parent_root = Path(runtime["parent_experiment_root"]).expanduser().resolve()
    output_root = Path(runtime["output_root"]).expanduser().resolve()
    if not parent_root.is_dir():
        raise DiagnosticContractError("parent R1 experiment root is missing")
    if output_root == parent_root or _inside(output_root, parent_root):
        raise DiagnosticContractError("diagnostic output must not mutate the parent R1 package")
    if create_output:
        output_root.mkdir(parents=True, exist_ok=True)

    parent_config_path = parent_root / "config" / "experiment.json"
    parent_config = load_parent_config(parent_config_path)
    if parent_config.get("protocol_id") != PARENT_PROTOCOL_ID:
        raise DiagnosticContractError("runtime parent protocol differs")
    if parent_config_sha256(parent_config) != PARENT_CONFIG_SHA256:
        raise DiagnosticContractError("runtime parent scientific config differs")

    report_path = Path(runtime["parent_formal_result_report"]).expanduser().resolve()
    parent_report = read_json(report_path)
    validate_parent_result_report(parent_report)
    report_sha256 = sha256_file(report_path)

    registry_path = Path(runtime["parent_checkpoint_registry"]).expanduser().resolve()
    registry = load_freeze_registry(registry_path, verify_checkpoint_files=False)
    registry_sha256 = sha256_file(registry_path)
    if parent_report.get("checkpoint_registry_sha256") != registry_sha256:
        raise DiagnosticContractError("parent report/checkpoint registry identity differs")
    if registry.get("scientific_config_sha256") != PARENT_CONFIG_SHA256:
        raise DiagnosticContractError("parent checkpoint registry config differs")

    predictor_paths = {
        int(seed): Path(path).expanduser().resolve()
        for seed, path in runtime["predictor_checkpoints"].items()
    }
    decoder_paths = {
        int(seed): Path(path).expanduser().resolve()
        for seed, path in runtime["decoder_checkpoints_optional"].items()
    }
    runtime_sources: BoundRuntimeSources | None
    if decoder_paths:
        runtime_sources = bind_runtime_sources(
            predictor_paths=predictor_paths,
            probe_paths=decoder_paths,
            device=runtime["device"],
        )
        predictors = dict(runtime_sources.predictors)
        probes = dict(runtime_sources.probes)
    else:
        runtime_sources = None
        predictors = {
            seed: bind_predictor(path, seed=seed, device=runtime["device"])
            for seed, path in sorted(predictor_paths.items())
        }
        probes = {}
    if set(predictors) != set(LINEAGE_SEEDS):
        raise DiagnosticContractError("runtime Predictor grid differs")

    store = FeatureStore(split="train", base=parent_root, runtime_sources=runtime_sources)
    explicit_feature_receipt = Path(runtime["parent_train_feature_receipt"]).expanduser().resolve()
    if not explicit_feature_receipt.is_file():
        raise DiagnosticContractError("explicit parent train FeatureStore receipt is missing")
    if sha256_file(explicit_feature_receipt) != store.receipt.get("receipt_sha256"):
        raise DiagnosticContractError("explicit/current train FeatureStore receipt differs")
    stable_feature = _stable_feature_receipt(store.receipt)
    if registry.get("train_feature_cache_receipt") != stable_feature:
        raise DiagnosticContractError("parent registry/current train FeatureStore differs")
    source_grid = stable_feature.get("source_identities")
    if not isinstance(source_grid, Mapping) or source_grid.get("predictors") != (
        _predictor_identities(predictors)
    ):
        raise DiagnosticContractError("train FeatureStore/runtime Predictor identities differ")
    for lineage_seed, bound_predictor in sorted(predictors.items()):
        _h_null, query_receipt = prepare_query_only_context(
            bound_predictor.model,
            batch_size=1,
        )
        validate_query_only_feature_binding(
            query_receipt.to_dict(),
            feature_receipt=stable_feature,
            lineage_seed=lineage_seed,
        )

    tau_path = Path(runtime["parent_neutral_tau_receipt"]).expanduser().resolve()
    neutral_tau, tau_receipt = load_neutral_tau(
        tau_path,
        base=parent_root,
        config=parent_config,
    )
    train_roots = tuple(load_root_manifest("train", base=parent_root, config=parent_config))
    train_context_rows = tuple(load_context_rows("train", base=parent_root, roots=train_roots))
    if len(train_roots) != 4096 or len(train_context_rows) != 4096 * 32:
        raise DiagnosticContractError("parent train fixed denominator differs")

    binding_receipt = {
        "schema_version": 1,
        "parent_protocol_id": PARENT_PROTOCOL_ID,
        "parent_git_commit": PARENT_GIT_COMMIT,
        "parent_scientific_config_sha256": PARENT_CONFIG_SHA256,
        "parent_confirmation_report_sha256": report_sha256,
        "parent_checkpoint_registry_sha256": registry_sha256,
        "parent_train_feature_cache_receipt": stable_feature,
        "parent_neutral_tau_receipt_sha256": sha256_file(tau_path),
        "parent_neutral_tau": neutral_tau,
        "predictor_identities": _predictor_identities(predictors),
        "probe_identities_optional": {
            str(seed): bound.identity.to_dict() for seed, bound in sorted(probes.items())
        },
        "source_split": "train",
        "train_root_count": len(train_roots),
        "train_context_row_count": len(train_context_rows),
        "validation_or_confirmation_materialized": False,
    }
    binding_receipt["content_sha256"] = sha256_bytes(canonical_json_bytes(binding_receipt))
    return BoundDiagnosticRuntime(
        runtime=dict(runtime),
        parent_root=parent_root,
        output_root=output_root,
        parent_config=dict(parent_config),
        parent_report=dict(parent_report),
        parent_report_sha256=report_sha256,
        parent_registry=dict(registry),
        parent_registry_sha256=registry_sha256,
        store=store,
        train_roots=train_roots,
        train_context_rows=train_context_rows,
        predictors=predictors,
        probes=probes,
        neutral_tau=neutral_tau,
        neutral_tau_receipt=dict(tau_receipt),
        binding_receipt=binding_receipt,
    )
