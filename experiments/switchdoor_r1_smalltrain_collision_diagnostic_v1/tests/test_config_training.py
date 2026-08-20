from __future__ import annotations

import copy
import hashlib
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from switchdoor_r1.adapter import build_adapter
from switchdoor_r1.sources import BoundPredictor, BoundSourceIdentity, state_dict_sha256

from switchdoor_r1_diag.config import (
    ADAPTER_SEEDS,
    LINEAGE_SEEDS,
    PANEL_SIZES,
    PARENT_CONFIG_SHA256,
    PARENT_GIT_COMMIT,
    PARENT_PROTOCOL_ID,
    PROTOCOL_ID,
    REGISTERED_SCIENTIFIC_CONFIG_SHA256,
    load_config,
    scientific_config_sha256,
    validate_config,
)
from switchdoor_r1_diag.contracts import DiagnosticContractError
from switchdoor_r1_diag.training import (
    ALGORITHMIC_FAILURE,
    COMPLETE,
    DiagnosticRun,
    _save_checkpoint,
    build_training_plan,
    freeze_checkpoint_registry,
    load_checkpoint_registry,
    load_diagnostic_checkpoint,
    load_diagnostic_milestone_adapters,
    root_schedule_sha256,
    train_diagnostic_job,
    training_source_receipt,
)


def test_config_fails_closed_on_selector_failure_and_decoder_mutations() -> None:
    config = load_config()
    assert len(scientific_config_sha256(config)) == 64
    mutations = []
    selector = copy.deepcopy(config)
    selector["data"]["selector"]["selection_seed"] += 1
    mutations.append(selector)
    failure = copy.deepcopy(config)
    failure["training"]["algorithmic_failure"]["registered_reasons"].pop()
    mutations.append(failure)
    decoder = copy.deepcopy(config)
    decoder["evaluation"]["decoder_effect_readout_enters_latent_pass"] = True
    mutations.append(decoder)
    collision = copy.deepcopy(config)
    collision["collision_audit"]["exact"]["target_identity"] = "target file path"
    mutations.append(collision)
    for mutated in mutations:
        with pytest.raises(DiagnosticContractError):
            validate_config(mutated)


def _query_context_sha256(lineage_seed: int) -> str:
    return hashlib.sha256(f"synthetic-query:{lineage_seed}".encode()).hexdigest()


def _query_receipt(lineage_seed: int) -> dict[str, object]:
    return {
        "batch_size": 1,
        "context_shape": [1, 128],
        "context_sha256": _query_context_sha256(lineage_seed),
        "zero_vs_nonzero_placeholder_exact": True,
        "all_history_valid_false": True,
        "support_transition_count": 2,
    }


def _synthetic_predictor_identity(lineage_seed: int) -> dict[str, object]:
    return {
        "source_type": "j2f_predictor",
        "seed": lineage_seed,
        "checkpoint_sha256": hashlib.sha256(f"checkpoint:{lineage_seed}".encode()).hexdigest(),
        "state_sha256": hashlib.sha256(f"state:{lineage_seed}".encode()).hexdigest(),
        "parameter_count": 1,
        "metadata": {"synthetic": True},
    }


def _feature_receipt(
    *,
    predictor_identities: dict[int, dict[str, object]] | None = None,
) -> dict[str, object]:
    identities = {lineage: _synthetic_predictor_identity(lineage) for lineage in LINEAGE_SEEDS}
    if predictor_identities:
        identities.update(predictor_identities)
    return {
        "schema_version": 1,
        "protocol_id": PARENT_PROTOCOL_ID,
        "scientific_config_sha256": PARENT_CONFIG_SHA256,
        "split": "train",
        "roots": 4096,
        "symbolic_rows": 4096 * 32,
        "feature_rows": 4096 * 32 * len(LINEAGE_SEEDS),
        "receipt_sha256": "a" * 64,
        "source_identities": {
            "predictors": {str(seed): identity for seed, identity in sorted(identities.items())},
            "probes": {},
        },
        "h_null": {
            str(seed): {
                **_query_receipt(seed),
                "artifact_path": f"data/features/history/{seed}/h_null.npy",
                "artifact_sha256": hashlib.sha256(f"h-null:{seed}".encode()).hexdigest(),
            }
            for seed in LINEAGE_SEEDS
        },
    }


def _terminal_receipt(
    run: DiagnosticRun,
    *,
    initial_state_sha256: str,
    final_state_sha256: str,
) -> dict[str, object]:
    root_ids = [f"root-{index:02d}" for index in range(run.panel_size)]
    predictor_identity = _synthetic_predictor_identity(run.lineage_seed)
    feature_receipt = _feature_receipt()
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": REGISTERED_SCIENTIFIC_CONFIG_SHA256,
        "status": COMPLETE,
        "run": asdict(run),
        "run_id": run.run_id,
        "fixed_final": True,
        "completed_updates": 2048,
        "failure_reason": None,
        "failure_update": None,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": 1.0e-3,
            "weight_decay": 0.0,
            "gradient_clip_norm": 1.0,
            "scheduler": "none",
            "updates": 2048,
            "full_panel_every_update": True,
            "root_exposures_per_selected_root": 2048,
            "micro_roots": 16,
        },
        "parent": {
            "protocol_id": PARENT_PROTOCOL_ID,
            "scientific_config_sha256": PARENT_CONFIG_SHA256,
            "git_commit": PARENT_GIT_COMMIT,
            "confirmation_report_sha256": "c" * 64,
            "train_feature_cache_receipt": feature_receipt,
        },
        "panel_manifest_sha256": "d" * 64,
        "root_ids": root_ids,
        "root_schedule_sha256": root_schedule_sha256(run, root_ids, 2048),
        "predictor_identity": predictor_identity,
        "query_only_receipt": _query_receipt(run.lineage_seed),
        "training_source_files": training_source_receipt(),
        "initial_adapter_state_sha256": initial_state_sha256,
        "final_adapter_state_sha256": final_state_sha256,
        "milestone_adapter_state_sha256": {
            str(update): initial_state_sha256 if update == 0 else final_state_sha256
            for update in (0, 128, 512, 1024, 2048)
        },
        "milestone_objectives": [
            {
                "update": update,
                "total": 0.0,
                "absolute": 0.0,
                "counterfactual": 0.0,
                "neutral_pair": 0.0,
                "neutral_base": 0.0,
            }
            for update in (0, 128, 512, 1024, 2048)
        ],
        "gradient_trace": [
            {
                "update": update,
                "full_panel_training_loss": 0.0,
                "absolute": 0.0,
                "counterfactual": 0.0,
                "neutral_pair": 0.0,
                "neutral_base": 0.0,
                "gradient_norm_before_clip": 0.0,
            }
            for update in range(1, 2049)
        ],
    }


def _changed_adapter_states(
    run: DiagnosticRun,
) -> tuple[torch.nn.Module, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    initial = build_adapter(run.adapter_seed)
    initial_state = {
        key: value.detach().cpu().clone() for key, value in initial.state_dict().items()
    }
    final = build_adapter(run.adapter_seed)
    with torch.no_grad():
        final.output.bias[0] = 0.125
    final_state = {key: value.detach().cpu().clone() for key, value in final.state_dict().items()}
    return final, initial_state, final_state


def test_checkpoint_registry_freezes_all_nested_outcomes(tmp_path: Path) -> None:
    plan = build_training_plan(
        panel_sizes=PANEL_SIZES,
        lineage_seeds=LINEAGE_SEEDS,
        adapter_seeds=ADAPTER_SEEDS,
    )
    paths: list[Path] = []
    for run in plan:
        adapter = build_adapter(run.adapter_seed)
        state = {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()}
        state_sha = state_dict_sha256(adapter)
        receipt = _terminal_receipt(
            run,
            initial_state_sha256=state_sha,
            final_state_sha256=state_sha,
        )
        path, _digest = _save_checkpoint(
            tmp_path / "checkpoints" / f"{run.run_id}.pt",
            adapter=adapter,
            milestone_states={update: state for update in (0, 128, 512, 1024, 2048)},
            receipt=receipt,
        )
        loaded, loaded_receipt, _loaded_digest = load_diagnostic_checkpoint(path)
        assert state_dict_sha256(loaded) == state_sha
        assert loaded_receipt["run_id"] == run.run_id
        paths.append(path)

    registry_path = tmp_path / "checkpoint_registry.json"
    registry, digest = freeze_checkpoint_registry(
        checkpoint_paths=paths,
        expected_plan=plan,
        output_path=registry_path,
    )
    assert registry["registered_run_count"] == 30
    assert registry["panel_root_ids"]["16"] == [f"root-{index:02d}" for index in range(16)]
    assert registry["panel_root_ids"]["32"] == [f"root-{index:02d}" for index in range(32)]
    loaded = load_checkpoint_registry(
        registry_path,
        expected_plan=plan,
        verify_checkpoints=True,
    )
    assert loaded["registry_sha256"] == digest
    with pytest.raises(DiagnosticContractError, match="all 30 outcomes"):
        freeze_checkpoint_registry(
            checkpoint_paths=paths[:-1],
            expected_plan=plan,
            output_path=tmp_path / "incomplete.json",
        )


def test_checkpoint_loader_recomputes_registered_fresh_initial_state(tmp_path: Path) -> None:
    run = DiagnosticRun(16, LINEAGE_SEEDS[0], ADAPTER_SEEDS[0])
    adapter, initial_state, final_state = _changed_adapter_states(run)
    receipt = _terminal_receipt(
        run,
        initial_state_sha256=state_dict_sha256(build_adapter(run.adapter_seed)),
        final_state_sha256=state_dict_sha256(adapter),
    )
    receipt["initial_adapter_state_sha256"] = "0" * 64
    receipt["milestone_adapter_state_sha256"]["0"] = "0" * 64
    path, _digest = _save_checkpoint(
        tmp_path / "forged-initial.pt",
        adapter=adapter,
        milestone_states={
            update: initial_state if update == 0 else final_state
            for update in (0, 128, 512, 1024, 2048)
        },
        receipt=receipt,
    )
    with pytest.raises(DiagnosticContractError, match="fresh seed"):
        load_diagnostic_checkpoint(path)


def test_checkpoint_loader_rejects_query_only_feature_identity_mismatch(tmp_path: Path) -> None:
    run = DiagnosticRun(16, LINEAGE_SEEDS[0], ADAPTER_SEEDS[0])
    adapter, initial_state, final_state = _changed_adapter_states(run)
    receipt = _terminal_receipt(
        run,
        initial_state_sha256=state_dict_sha256(build_adapter(run.adapter_seed)),
        final_state_sha256=state_dict_sha256(adapter),
    )
    receipt["query_only_receipt"]["context_sha256"] = "0" * 64
    path, _digest = _save_checkpoint(
        tmp_path / "mismatched-query.pt",
        adapter=adapter,
        milestone_states={
            update: initial_state if update == 0 else final_state
            for update in (0, 128, 512, 1024, 2048)
        },
        receipt=receipt,
    )
    with pytest.raises(DiagnosticContractError, match="query-only h_null identity"):
        load_diagnostic_checkpoint(path)


@pytest.mark.parametrize("mutation", ("missing_optimizer", "forged_schedule"))
def test_checkpoint_loader_rejects_optimizer_or_exposure_forgery(
    tmp_path: Path,
    mutation: str,
) -> None:
    run = DiagnosticRun(16, LINEAGE_SEEDS[0], ADAPTER_SEEDS[0])
    adapter, initial_state, final_state = _changed_adapter_states(run)
    receipt = _terminal_receipt(
        run,
        initial_state_sha256=state_dict_sha256(build_adapter(run.adapter_seed)),
        final_state_sha256=state_dict_sha256(adapter),
    )
    if mutation == "missing_optimizer":
        receipt.pop("optimizer")
    else:
        receipt["root_schedule_sha256"] = "0" * 64
    path, _digest = _save_checkpoint(
        tmp_path / f"{mutation}.pt",
        adapter=adapter,
        milestone_states={
            update: initial_state if update == 0 else final_state
            for update in (0, 128, 512, 1024, 2048)
        },
        receipt=receipt,
    )
    with pytest.raises(DiagnosticContractError):
        load_diagnostic_checkpoint(path)


def test_checkpoint_loader_accepts_finite_zero_gradient_unchanged_complete(
    tmp_path: Path,
) -> None:
    run = DiagnosticRun(16, LINEAGE_SEEDS[0], ADAPTER_SEEDS[0])
    adapter = build_adapter(run.adapter_seed)
    state_sha = state_dict_sha256(adapter)
    state = {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()}
    receipt = _terminal_receipt(
        run,
        initial_state_sha256=state_sha,
        final_state_sha256=state_sha,
    )
    path, _digest = _save_checkpoint(
        tmp_path / "fresh-labeled-complete.pt",
        adapter=adapter,
        milestone_states={update: state for update in (0, 128, 512, 1024, 2048)},
        receipt=receipt,
    )
    loaded, loaded_receipt, _digest = load_diagnostic_checkpoint(path)
    assert state_dict_sha256(loaded) == state_sha
    assert loaded_receipt["status"] == COMPLETE
    assert all(row["gradient_norm_before_clip"] == 0.0 for row in loaded_receipt["gradient_trace"])


class _FakePredictor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor([1.0]), requires_grad=False)


class _FakeBatch:
    def to(self, _device: torch.device) -> _FakeBatch:
        return self


class _FakeStore:
    def __init__(self, identity: BoundSourceIdentity) -> None:
        self.receipt = _feature_receipt(
            predictor_identities={identity.seed: identity.to_dict()},
        )
        self.receipt["receipt_path"] = "/runtime-only/feature_cache_train.json"

    def batch(self, _roots: tuple[str, ...], *, lineage_seed: int) -> _FakeBatch:
        assert lineage_seed == LINEAGE_SEEDS[0]
        return _FakeBatch()


class _FakeTerms:
    def __init__(self, adapter: torch.nn.Module) -> None:
        self.total = sum(parameter.square().mean() for parameter in adapter.parameters())

    def detached(self) -> dict[str, float]:
        value = float(self.total.detach())
        return {
            "total": value,
            "absolute": value,
            "counterfactual": value,
            "neutral_pair": value,
            "neutral_base": value,
        }


class _NonfiniteFakeTerms(_FakeTerms):
    def __init__(self, adapter: torch.nn.Module) -> None:
        self.total = sum(parameter.sum() for parameter in adapter.parameters()) * float("nan")


class _FakeQueryReceipt:
    def to_dict(self) -> dict[str, object]:
        return _query_receipt(LINEAGE_SEEDS[0])


def test_fixed_2048_update_training_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from switchdoor_r1_diag import training as module

    model = _FakePredictor().eval()
    identity = BoundSourceIdentity(
        source_type="j2f_predictor",
        seed=LINEAGE_SEEDS[0],
        checkpoint_sha256="f" * 64,
        state_sha256=state_dict_sha256(model),
        parameter_count=1,
        metadata={"synthetic": True},
    )
    bound = BoundPredictor(model=model, residual_scale=1.0, identity=identity)
    monkeypatch.setattr(
        module,
        "prepare_query_only_context",
        lambda _predictor, batch_size: (
            torch.zeros(batch_size, 128),
            _FakeQueryReceipt(),
        ),
    )
    monkeypatch.setattr(
        module,
        "compute_training_batch_loss",
        lambda **kwargs: _FakeTerms(kwargs["adapter"]),
    )
    run = DiagnosticRun(16, LINEAGE_SEEDS[0], ADAPTER_SEEDS[0])
    result = train_diagnostic_job(
        protocol_id=PROTOCOL_ID,
        scientific_config_sha256=REGISTERED_SCIENTIFIC_CONFIG_SHA256,
        parent_protocol_id=PARENT_PROTOCOL_ID,
        parent_config_sha256=PARENT_CONFIG_SHA256,
        parent_commit=PARENT_GIT_COMMIT,
        parent_result_sha256="c" * 64,
        panel_manifest_sha256="d" * 64,
        run=run,
        root_ids=tuple(f"root-{index:02d}" for index in range(16)),
        bound_predictor=bound,
        store=_FakeStore(identity),  # type: ignore[arg-type]
        checkpoint_path=tmp_path / "fixed-final.pt",
        updates=2048,
        learning_rate=1.0e-3,
        weight_decay=0.0,
        gradient_clip_norm=1.0,
        milestones=(0, 128, 512, 1024, 2048),
        micro_roots=16,
    )
    assert result.receipt["status"] == COMPLETE
    assert result.receipt["completed_updates"] == 2048
    assert [row["update"] for row in result.receipt["gradient_trace"]] == list(range(1, 2049))
    assert [row["update"] for row in result.receipt["milestone_objectives"]] == [
        0,
        128,
        512,
        1024,
        2048,
    ]
    milestones, receipt, digest = load_diagnostic_milestone_adapters(
        result.checkpoint_path,
        expected_sha256=result.checkpoint_sha256,
    )
    assert set(milestones) == {0, 128, 512, 1024, 2048}
    assert receipt["initial_adapter_state_sha256"] != receipt["final_adapter_state_sha256"]
    assert digest == result.checkpoint_sha256


def test_initial_nonfinite_objective_is_a_registered_terminal_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from switchdoor_r1_diag import training as module

    model = _FakePredictor().eval()
    identity = BoundSourceIdentity(
        source_type="j2f_predictor",
        seed=LINEAGE_SEEDS[0],
        checkpoint_sha256="f" * 64,
        state_sha256=state_dict_sha256(model),
        parameter_count=1,
        metadata={"synthetic": True},
    )
    bound = BoundPredictor(model=model, residual_scale=1.0, identity=identity)
    monkeypatch.setattr(
        module,
        "prepare_query_only_context",
        lambda _predictor, batch_size: (
            torch.zeros(batch_size, 128),
            _FakeQueryReceipt(),
        ),
    )
    monkeypatch.setattr(
        module,
        "compute_training_batch_loss",
        lambda **kwargs: _NonfiniteFakeTerms(kwargs["adapter"]),
    )
    run = DiagnosticRun(16, LINEAGE_SEEDS[0], ADAPTER_SEEDS[0])
    result = train_diagnostic_job(
        protocol_id=PROTOCOL_ID,
        scientific_config_sha256=REGISTERED_SCIENTIFIC_CONFIG_SHA256,
        parent_protocol_id=PARENT_PROTOCOL_ID,
        parent_config_sha256=PARENT_CONFIG_SHA256,
        parent_commit=PARENT_GIT_COMMIT,
        parent_result_sha256="c" * 64,
        panel_manifest_sha256="d" * 64,
        run=run,
        root_ids=tuple(f"root-{index:02d}" for index in range(16)),
        bound_predictor=bound,
        store=_FakeStore(identity),  # type: ignore[arg-type]
        checkpoint_path=tmp_path / "initial-failure.pt",
        updates=2048,
        learning_rate=1.0e-3,
        weight_decay=0.0,
        gradient_clip_norm=1.0,
        milestones=(0, 128, 512, 1024, 2048),
        micro_roots=16,
    )
    assert result.receipt["status"] == ALGORITHMIC_FAILURE
    assert result.receipt["completed_updates"] == 0
    assert result.receipt["failure_update"] == 0
    assert result.receipt["gradient_trace"] == []
    assert result.receipt["milestone_objectives"] == []
    _adapter, loaded, _digest = load_diagnostic_checkpoint(result.checkpoint_path)
    assert loaded["status"] == ALGORITHMIC_FAILURE


@pytest.mark.parametrize(("objective_call", "failure_update"), [(2, 128), (5, 2048)])
def test_nonfinite_milestone_objective_restores_last_finite_terminal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    objective_call: int,
    failure_update: int,
) -> None:
    from switchdoor_r1_diag import training as module

    model = _FakePredictor().eval()
    identity = BoundSourceIdentity(
        source_type="j2f_predictor",
        seed=LINEAGE_SEEDS[0],
        checkpoint_sha256="f" * 64,
        state_sha256=state_dict_sha256(model),
        parameter_count=1,
        metadata={"synthetic": True},
    )
    bound = BoundPredictor(model=model, residual_scale=1.0, identity=identity)
    monkeypatch.setattr(
        module,
        "prepare_query_only_context",
        lambda _predictor, batch_size: (
            torch.zeros(batch_size, 128),
            _FakeQueryReceipt(),
        ),
    )
    objective_calls = 0

    def terms(**kwargs):
        nonlocal objective_calls
        if not torch.is_grad_enabled():
            objective_calls += 1
            if objective_calls == objective_call:
                return _NonfiniteFakeTerms(kwargs["adapter"])
        return _FakeTerms(kwargs["adapter"])

    monkeypatch.setattr(module, "compute_training_batch_loss", terms)
    run = DiagnosticRun(16, LINEAGE_SEEDS[0], ADAPTER_SEEDS[0])
    result = train_diagnostic_job(
        protocol_id=PROTOCOL_ID,
        scientific_config_sha256=REGISTERED_SCIENTIFIC_CONFIG_SHA256,
        parent_protocol_id=PARENT_PROTOCOL_ID,
        parent_config_sha256=PARENT_CONFIG_SHA256,
        parent_commit=PARENT_GIT_COMMIT,
        parent_result_sha256="c" * 64,
        panel_manifest_sha256="d" * 64,
        run=run,
        root_ids=tuple(f"root-{index:02d}" for index in range(16)),
        bound_predictor=bound,
        store=_FakeStore(identity),  # type: ignore[arg-type]
        checkpoint_path=tmp_path / f"milestone-failure-{failure_update}.pt",
        updates=2048,
        learning_rate=1.0e-3,
        weight_decay=0.0,
        gradient_clip_norm=1.0,
        milestones=(0, 128, 512, 1024, 2048),
        micro_roots=16,
    )
    assert result.receipt["status"] == ALGORITHMIC_FAILURE
    assert result.receipt["completed_updates"] == failure_update - 1
    assert result.receipt["failure_update"] == failure_update
    assert len(result.receipt["gradient_trace"]) == failure_update - 1
    assert failure_update not in {row["update"] for row in result.receipt["milestone_objectives"]}
    _adapter, loaded, _digest = load_diagnostic_checkpoint(result.checkpoint_path)
    assert loaded["status"] == ALGORITHMIC_FAILURE
