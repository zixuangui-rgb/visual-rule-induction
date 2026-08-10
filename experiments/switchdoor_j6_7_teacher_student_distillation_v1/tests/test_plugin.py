from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from j67_teacher_student.config import DEFAULT_CONFIG, load_config
from j67_teacher_student.plugin import (
    Direct49TeacherPlugin,
    DistilledStudentPlugin,
    build_student_plugin,
    build_teacher_plugin,
)


def _minimal_suite() -> dict:
    return {"protocol_id": "switchdoor-j6-method-suite-v1"}


def test_registered_plugin_recipes() -> None:
    teacher = build_teacher_plugin()
    student = build_student_plugin()
    assert teacher.recipe_id == "j67.direct49_teacher"
    assert student.recipe_id == "j67.global16_distilled_student"
    assert set(student.method_config) == {
        "protocol_id",
        "teacher",
        "distillation",
    }


def test_both_plugins_build_the_registered_bridge_from_the_shared_suite() -> None:
    from switchdoor_j6_method_core import load_suite_config

    method = load_config()
    suite_path = (
        DEFAULT_CONFIG.parent.parent
        / method["shared_suite_contract"]["config_relative_path"]
    ).resolve()
    suite = load_suite_config(suite_path)
    teacher = build_teacher_plugin().build_projector(
        llm_hidden_size=64,
        suite_config=suite,
    )
    student = build_student_plugin().build_projector(
        llm_hidden_size=64,
        suite_config=suite,
    )
    assert teacher.patch_count == 49
    assert student.patch_count == 49
    assert student.soft_tokens_per_frame == 16


def test_teacher_delegates_the_complete_scientific_flow_to_core(monkeypatch) -> None:
    calls = []
    backend = object()
    monkeypatch.setattr(
        "switchdoor_j6_method_core.runner.load_tensor_backend",
        lambda runtime, **kwargs: calls.append(("load", runtime, kwargs)) or backend,
    )
    monkeypatch.setattr(
        "switchdoor_j6_method_core.runner.run_two_stage_training",
        lambda request, **kwargs: (
            calls.append(("run", request, kwargs))
            or {"recipe_id": Direct49TeacherPlugin.recipe_id}
        ),
    )
    result = build_teacher_plugin().train(
        SimpleNamespace(runtime={}, suite_config=_minimal_suite())
    )
    assert result["recipe_id"] == Direct49TeacherPlugin.recipe_id
    assert [call[0] for call in calls] == ["load", "run"]
    assert calls[1][2]["backend"] is backend
    assert calls[1][2]["method"].recipe_id == Direct49TeacherPlugin.recipe_id
    assert calls[1][2]["method"].lineage is None


def test_student_passes_only_same_seed_teacher_artifact_lineage_to_core(
    tmp_path, monkeypatch
) -> None:
    teacher_receipt = {
        "recipe_id": Direct49TeacherPlugin.recipe_id,
        "training_seed": 2026081601,
        "alignment_checkpoint_path": "/server/teacher/alignment",
        "alignment_checkpoint_identity": "a" * 64,
    }
    receipt_path = tmp_path / "training_receipt.json"
    receipt_path.write_text(json.dumps(teacher_receipt), encoding="utf-8")
    final_checkpoint = tmp_path / "student_final"
    final_checkpoint.mkdir()
    (final_checkpoint / "training_meta.json").write_text(
        json.dumps(
            {
                "runner_audit": {
                    "method_metadata": {
                        "teacher_connection_exported_or_active_during_rule_sft_or_inference": False
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    runtime = {"teacher_training_receipts": {"2026081601": str(receipt_path)}}
    calls = []
    backend = object()
    monkeypatch.setattr(
        "switchdoor_j6_method_core.runner.load_tensor_backend",
        lambda runtime, **kwargs: calls.append(("load", runtime, kwargs)) or backend,
    )
    monkeypatch.setattr(
        "switchdoor_j6_method_core.runner.run_two_stage_training",
        lambda request, **kwargs: (
            calls.append(("run", request, kwargs))
            or {
                "recipe_id": DistilledStudentPlugin.recipe_id,
                "checkpoint_path": str(final_checkpoint),
            }
        ),
    )
    request = SimpleNamespace(
        runtime=runtime,
        suite_config=_minimal_suite(),
        seed=2026081601,
    )
    result = build_student_plugin().train(request)
    assert result["recipe_id"] == DistilledStudentPlugin.recipe_id
    assert calls[1][2]["method"].lineage == {
        "teacher_alignment_checkpoint_path": "/server/teacher/alignment",
        "teacher_alignment_checkpoint_identity": "a" * 64,
    }

    request.seed = 2026081602
    with pytest.raises(RuntimeError, match="same-seed teacher"):
        build_student_plugin().train(request)


def test_student_rejects_teacher_connection_in_final_checkpoint(tmp_path) -> None:
    checkpoint = tmp_path / "student_final"
    checkpoint.mkdir()
    (checkpoint / "training_meta.json").write_text(
        json.dumps(
            {
                "runner_audit": {
                    "method_metadata": {
                        "teacher_connection_exported_or_active_during_rule_sft_or_inference": True
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="teacher removal"):
        DistilledStudentPlugin._validate_teacher_disconnected(str(checkpoint))


def test_core_alignment_batch_keeps_host_ids_and_supervision_out_of_model_payload() -> (
    None
):
    """Spy on the exact batch boundary consumed by a tensor backend."""

    from switchdoor_j6_method_core.alignment import (
        AlignmentTrainingInput,
        EligibleMutation,
        SemanticAtom,
    )
    from switchdoor_j6_method_core.runner import _alignment_batches
    from switchdoor_j6_method_core.schedule import FrozenSchedule

    family_counts = {
        "scene": 4,
        "atomic": 12,
        "spatial": 8,
        "transition": 8,
        "history": 4,
    }
    records = []
    for root_index in range(2):
        for family, count in family_counts.items():
            for index in range(count):
                atom = SemanticAtom(
                    fact_path="frame[0].red_door",
                    field="red_door",
                    value="open",
                    allowed_values=("closed", "open"),
                    evidence_frame_indices=(0,),
                )
                mutation = EligibleMutation(
                    fact_path=atom.fact_path,
                    field=atom.field,
                    original_value="open",
                    alternative_value="closed",
                )
                records.append(
                    AlignmentTrainingInput(
                        record_key=f"HOST_ONLY_RECORD_{root_index}_{family}_{index}",
                        balance_root_key=f"HOST_ONLY_ROOT_{root_index}",
                        family=family,
                        frame_ids=(f"HOST_ONLY_FRAME_{root_index}_{family}_{index}",),
                        actions=(),
                        question="Report the red door state.",
                        target_text="The red door is open.",
                        candidate_texts=(
                            "The red door is open.",
                            "The red door is closed.",
                        ),
                        semantic_atoms=(atom,),
                        eligible_mutations=(mutation,),
                        verbalization_template="atomic.red_door.v1",
                        witness_kind=None,
                    )
                )
    keys = tuple(record.record_key for record in records)
    request = SimpleNamespace(
        alignment_records=records,
        alignment_schedule=FrozenSchedule(epochs=(keys,), identity="0" * 64),
        alignment_family_weights={family: 0.2 for family in family_counts},
        suite_config={
            "training": {
                "alignment_global_effective_batch": 72,
                "optimizer": "adamw",
                "alignment_learning_rate": 1e-4,
                "rule_lora_learning_rate": 2e-5,
                "scheduler": "cosine",
                "warmup_ratio": 0.03,
                "weight_decay": 0.01,
                "max_grad_norm": 1.0,
            },
            "data": {
                "broad_alignment": {
                    "loss_reduction": (
                        "mean_within_root_and_family_then_equal_weight_families"
                    )
                }
            },
            "recipe_contracts": {
                DistilledStudentPlugin.recipe_id: {
                    "alignment_objectives": [
                        "broad_generation",
                        "teacher_hidden_distillation",
                        "teacher_observable_candidate_distribution_distillation",
                    ]
                }
            },
        },
    )
    batches = _alignment_batches(request, DistilledStudentPlugin.recipe_id)
    assert len(batches) == 1
    for item in batches[0].items:
        assert set(item.model_input) == {
            "frame_indices",
            "incoming_actions",
            "question",
        }
        visible = json.dumps(item.model_input, sort_keys=True)
        assert "HOST_ONLY_FRAME" not in visible
        assert "HOST_ONLY_RECORD" not in visible
        assert "HOST_ONLY_ROOT" not in visible
        assert item.target_text not in visible
        assert all(
            candidate.text not in visible for candidate in item.observable_candidates
        )
        assert item.latent_frame_ids[0].startswith("HOST_ONLY_FRAME_")
