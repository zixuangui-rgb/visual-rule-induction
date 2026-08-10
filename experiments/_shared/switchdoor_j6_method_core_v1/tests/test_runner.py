from __future__ import annotations

from pathlib import Path

import pytest
from test_contract_alignment import make_record

from switchdoor_j6_method_core import (
    EvaluationRequest,
    MethodRuntimeSpec,
    PublicRuleInput,
    RuleTrainingInput,
    TrainingRequest,
    checkpoint_artifact_identity,
    run_candidate_evaluation,
    run_two_stage_training,
)
from switchdoor_j6_method_core.alignment import FAMILY_QUOTAS
from switchdoor_j6_method_core.io import sha256_json
from switchdoor_j6_method_core.runner import _alignment_batches
from switchdoor_j6_method_core.schedule import FrozenSchedule
from switchdoor_j6_method_core.smoke_backend import SmokeTensorBackend


def _bindings(suite_config: dict) -> dict[str, str]:
    from switchdoor_j6_method_core.artifacts import REQUIRED_BINDINGS

    return {name: sha256_json([name, "test"]) for name in REQUIRED_BINDINGS}


def _attestation(config: dict) -> dict:
    llm = config["language_model"]
    encoder = config["encoder"]
    return {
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
        "verification_basis": "programmatically_verified",
    }


def _training_request(tmp_path: Path, suite_config: dict) -> TrainingRequest:
    records = []
    for root_index in range(2):
        for family, quota in FAMILY_QUOTAS.items():
            for index in range(quota * 4):
                records.append(
                    make_record(
                        f"r{root_index}-{family}-{index}",
                        f"root-{root_index}",
                        family,
                    )
                )
    from switchdoor_j6_method_core import sanitize_alignment_records

    alignment, _ = sanitize_alignment_records(records)
    alignment_order = tuple(item.record_key for item in alignment)
    alignment_schedule = FrozenSchedule(
        epochs=(alignment_order, alignment_order),
        identity=sha256_json([alignment_order, alignment_order]),
    )
    rules = []
    from switchdoor_j6_method_core.domain import canonical_rule_target

    for root in range(2):
        for rule_id in ("C0", "C1", "C2", "C3"):
            public = PublicRuleInput(
                record_key=f"rule-{root}-{rule_id}",
                frame_ids=("unused",),
                actions=(),
                latent_dir=tmp_path,
                feature_hashes={},
            )
            rules.append(RuleTrainingInput(public, canonical_rule_target(rule_id)))
    rule_order = tuple(item.public.record_key for item in rules)
    rule_schedule = FrozenSchedule(
        epochs=tuple(rule_order for _ in range(5)),
        identity=sha256_json([rule_order] * 5),
    )
    bindings = _bindings(suite_config)
    runtime = {
        "smoke_backend_only": True,
        "execution_attestation": _attestation(suite_config),
        "raw_projector_initialization": {"unused": True},
        "lora_initialization": {"unused": True},
        "paired_stochastic_stream": {"unused": True},
    }
    return TrainingRequest(
        suite_config=suite_config,
        runtime=runtime,
        seed=2026081601,
        rule_training_examples=rules,
        alignment_records=alignment,
        alignment_schedule=alignment_schedule,
        rule_schedule=rule_schedule,
        alignment_family_weights=suite_config["data"]["broad_alignment"][
            "family_loss_weights"
        ],
        scientific_bindings=bindings,
        data_dir=tmp_path,
        latent_dir=tmp_path,
        output_dir=tmp_path / "run",
    )


def test_alignment_batches_preserve_two_complete_root_blocks(
    tmp_path: Path, suite_config: dict
) -> None:
    request = _training_request(tmp_path, suite_config)
    batches = _alignment_batches(request, "common.global16_reference")
    assert len(batches) == 2
    for batch in batches:
        assert len(batch.items) == 72
        assert sum(item.loss_weight for item in batch.items) == pytest.approx(1.0)
        by_root_family: dict[tuple[str, str], float] = {}
        lookup = {item.record_key: item for item in request.alignment_records}
        for item in batch.items:
            source = lookup[item.record_key]
            key = (source.balance_root_key, source.family)
            by_root_family[key] = by_root_family.get(key, 0.0) + item.loss_weight
        assert len(by_root_family) == 10
        assert {round(value, 12) for value in by_root_family.values()} == {0.1}


def test_common_runner_executes_two_stages_and_live_artifacts(
    tmp_path: Path, suite_config: dict
) -> None:
    request = _training_request(tmp_path, suite_config)
    backend = SmokeTensorBackend(dict(request.runtime))
    method = MethodRuntimeSpec("common.global16_reference")
    receipt = run_two_stage_training(request, backend=backend, method=method)
    assert receipt["alignment_epochs"] == 2
    assert receipt["rule_sft_epochs"] == 5
    assert receipt["runner_audit"]["alignment_updates"] == 2
    assert receipt["runner_audit"]["rule_sft_updates"] == 5
    assert backend.context["latent_dir"] == str(request.latent_dir.resolve())
    assert (
        checkpoint_artifact_identity(receipt["checkpoint_path"])
        == receipt["checkpoint_identity"]
    )
    weight = Path(receipt["checkpoint_path"]) / "trainable_weights.bin"
    weight.write_bytes(b"tampered")
    assert (
        checkpoint_artifact_identity(receipt["checkpoint_path"])
        != receipt["checkpoint_identity"]
    )


def test_reference_evaluation_returns_only_public_key_and_four_field_scores(
    tmp_path: Path, suite_config: dict
) -> None:
    request = _training_request(tmp_path, suite_config)
    backend = SmokeTensorBackend(dict(request.runtime))
    method = MethodRuntimeSpec("common.global16_reference")
    receipt = run_two_stage_training(request, backend=backend, method=method)
    public = [item.public for item in request.rule_training_examples]
    evaluation = EvaluationRequest(
        suite_config=suite_config,
        runtime=request.runtime,
        checkpoint_receipt=receipt,
        examples=public,
        split="dev",
        data_dir=tmp_path,
        latent_dir=tmp_path,
        output_dir=tmp_path / "eval",
    )
    rows = run_candidate_evaluation(evaluation, backend=backend, method=method)
    assert len(rows) == 8
    assert all(set(row) == {"record_key", "candidate_field_scores"} for row in rows)
    assert all(
        set(row["candidate_field_scores"]) == {"C0", "C1", "C2", "C3"} for row in rows
    )
