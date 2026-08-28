from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import switchdoor_bridge.cli as cli_module
from switchdoor_bridge.adapters import render_true_observation, true_seven_fields
from switchdoor_bridge.analysis import analyze_rows
from switchdoor_bridge.audit import AuditError, audit_rows
from switchdoor_bridge.cli import build_parser
from switchdoor_bridge.experiment import (
    StageRoot,
    configured_probe_heads,
    iter_stage_rows,
    load_experiment_config,
    root_manifest_sha256,
    run_stage_to_jsonl,
    validate_experiment_config,
)
from switchdoor_bridge.freeze import (
    FreezeMismatchError,
    create_scientific_freeze,
    verify_scientific_freeze,
)
from switchdoor_bridge.layouts import canonical_orbit_hash
from switchdoor_oracle.model import WorldState
from switchdoor_oracle.scenarios import make_scenarios


SEEDS = (2026072901, 2026072902, 2026072903)


class ExactRenderedObserver:
    """Dependency-free image lookup that emulates a perfect frozen probe."""

    def __init__(self, spec) -> None:
        self.predictions: dict[bytes, dict[int, dict[str, int]]] = {}
        for row in range(spec.grid_size):
            for col in range(spec.grid_size):
                if (row, col) in spec.walls:
                    continue
                for red_open in (False, True):
                    for blue_open in (False, True):
                        if (row, col) == spec.red_door and not red_open:
                            continue
                        if (row, col) == spec.blue_door and not blue_open:
                            continue
                        state = WorldState(
                            agent=(row, col),
                            red_door_open=red_open,
                            blue_door_open=blue_open,
                            terminated=(row, col) == spec.goal,
                        )
                        rendered = render_true_observation(
                            spec, state, resolution=896
                        )
                        fields = true_seven_fields(spec, state)
                        self.predictions[rendered.png] = {
                            seed: dict(fields) for seed in SEEDS
                        }

    def predict(self, image: bytes) -> dict[int, dict[str, int]]:
        return self.predictions[image]


class InvalidWallObserver:
    def predict(self, image: bytes) -> dict[int, dict[str, int]]:
        del image
        prediction = {
            "agent_position": 0,
            "red_switch_position": 0,
            "blue_switch_position": 0,
            "red_door_position": 0,
            "red_door_state": 0,
            "blue_door_position": 0,
            "blue_door_state": 0,
        }
        return {seed: dict(prediction) for seed in SEEDS}


def _one_root_config() -> tuple[dict, StageRoot]:
    config = deepcopy(load_experiment_config())
    for stage in config["stages"]:
        if stage["stage_id"] == "canonical_smoke":
            stage["root_count"] = 1
            stage["scenario_ids"] = ["canonical"]
    spec = make_scenarios()["canonical"].spec
    root = StageRoot(
        root_id="canonical",
        split="canonical_smoke",
        orbit_hash=canonical_orbit_hash(spec),
        world_spec=spec,
    )
    return config, root


def _run_rows(observer) -> tuple[dict, StageRoot, list[dict], str]:
    config, root = _one_root_config()
    manifest = root_manifest_sha256((root,), None)
    rows = list(
        iter_stage_rows(
            config=config,
            stage_id="canonical_smoke",
            roots=(root,),
            observer=observer,
            manifest_sha256=manifest,
        )
    )
    return config, root, rows, manifest


def test_four_condition_denominator_and_condition_success_definition() -> None:
    config, root = _one_root_config()
    config, root, rows, manifest = _run_rows(
        ExactRenderedObserver(root.world_spec)
    )
    assert len(rows) == 32
    assert sum(row["condition_id"] == "symbolic_full_rule" for row in rows) == 4
    assert sum(row["condition_id"] == "symbolic_state_only" for row in rows) == 4
    assert sum(row["condition_id"] == "visual_full_rule" for row in rows) == 12
    assert sum(row["condition_id"] == "visual_state_only" for row in rows) == 12
    assert all(row["condition_success"] for row in rows)
    assert all(
        row["probe_seed"] is None
        for row in rows
        if row["condition_id"].startswith("symbolic")
    )
    report = audit_rows(
        config=config,
        stage_id="canonical_smoke",
        rows=rows,
        roots=(root,),
        manifest_sha256=manifest,
        freeze_sha256=None,
    )
    assert report["valid"] is True
    assert report["raw_row_count"] == 32
    assert report["performance_gate_applied"] is False


def test_invalid_visual_predictions_remain_in_fixed_denominator() -> None:
    config, root, rows, manifest = _run_rows(InvalidWallObserver())
    assert len(rows) == 32
    visual = [
        row for row in rows if row["condition_id"].startswith("visual")
    ]
    assert len(visual) == 24
    assert all(not row["condition_success"] for row in visual)
    assert all(row["failure_reason"] == "invalid_visual_state" for row in visual)
    assert all(row["observer_calls"] == 1 for row in visual)
    report = audit_rows(
        config=config,
        stage_id="canonical_smoke",
        rows=rows,
        roots=(root,),
        manifest_sha256=manifest,
        freeze_sha256=None,
    )
    assert report["valid"] is True


def test_analysis_reports_visual_seeds_separately_and_bootstraps_roots() -> None:
    config, root = _one_root_config()
    config["analysis"]["bootstrap_iterations"] = 100
    config, root, rows, _ = _run_rows(ExactRenderedObserver(root.world_spec))
    config["analysis"]["bootstrap_iterations"] = 100
    report = analyze_rows(config, "canonical_smoke", rows)
    assert report["primary_metric"] == "root_all_four_rules_condition_success"
    assert set(report["groups"]) == {
        "symbolic_full_rule",
        "symbolic_state_only",
        "visual_full_rule::seed_2026072901",
        "visual_full_rule::seed_2026072902",
        "visual_full_rule::seed_2026072903",
        "visual_state_only::seed_2026072901",
        "visual_state_only::seed_2026072902",
        "visual_state_only::seed_2026072903",
    }
    for group in report["groups"].values():
        primary = group["metrics"]["root_all_four_rules_condition_success"]
        assert primary["bootstrap_unit"] == "root_id"
        assert primary["bootstrap_iterations"] == 100
        assert primary["root_count"] == 1


def test_missing_row_fails_fixed_denominator_audit() -> None:
    config, root = _one_root_config()
    config, root, rows, manifest = _run_rows(
        ExactRenderedObserver(root.world_spec)
    )
    with pytest.raises(AuditError, match="fixed denominator"):
        audit_rows(
            config=config,
            stage_id="canonical_smoke",
            rows=rows[:-1],
            roots=(root,),
            manifest_sha256=manifest,
            freeze_sha256=None,
        )


def test_narrow_freeze_detects_source_change(tmp_path: Path) -> None:
    root = tmp_path / "experiment"
    (root / "config").mkdir(parents=True)
    (root / "src" / "package").mkdir(parents=True)
    (root / "config" / "experiment.json").write_text(
        '{"protocol_id":"test"}\n',
        encoding="utf-8",
    )
    source = root / "src" / "package" / "core.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    manifest_path = root / "artifacts" / "scientific_freeze.json"
    created = create_scientific_freeze(root, manifest_path)
    assert verify_scientific_freeze(root, manifest_path) == created
    source.write_text("VALUE = 2\n", encoding="utf-8")
    with pytest.raises(FreezeMismatchError, match="changed after freeze"):
        verify_scientific_freeze(root, manifest_path)


def test_confirmation_cannot_run_without_freeze(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires a scientific freeze"):
        run_stage_to_jsonl(
            experiment_root=Path(__file__).resolve().parents[1],
            stage_id="confirmation",
            output_path=tmp_path / "results.jsonl",
            observer=InvalidWallObserver(),
            roots_path=tmp_path / "confirmation.jsonl",
        )


def test_config_validation_binds_action_and_frozen_visual_contracts() -> None:
    config = load_experiment_config()
    wrong_action = deepcopy(config)
    wrong_action["action_contract"]["legacy_to_oracle"]["INTERACT"] = "move_up"
    with pytest.raises(ValueError, match="action_contract"):
        validate_experiment_config(wrong_action)

    wrong_checkpoint = deepcopy(config)
    wrong_checkpoint["visual_observer"]["encoder"]["checkpoint_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="visual_observer"):
        validate_experiment_config(wrong_checkpoint)


def test_probe_head_binding_allows_pending_but_run_requires_frozen(
    tmp_path: Path,
) -> None:
    config = deepcopy(load_experiment_config())
    for item in config["visual_observer"]["probe"]["heads"]:
        item["sha256"] = None
        item["status"] = "pending_fixed_training"
    pending = configured_probe_heads(config, experiment_root=tmp_path)
    assert [item.status for item in pending] == [
        "pending_fixed_training",
    ] * 3
    assert all(item.sha256 is None for item in pending)

    with pytest.raises(ValueError, match="frozen_selected"):
        configured_probe_heads(
            config,
            experiment_root=tmp_path,
            require_frozen=True,
        )

    expected_hashes: dict[int, str] = {}
    for index, item in enumerate(
        config["visual_observer"]["probe"]["heads"],
        start=1,
    ):
        digest = f"{index:064x}"
        item["sha256"] = digest
        item["status"] = "frozen_selected"
        expected_hashes[item["seed"]] = digest
    frozen = configured_probe_heads(
        config,
        experiment_root=tmp_path,
        require_frozen=True,
        runtime_directory=tmp_path / "runtime-heads",
    )
    assert {item.seed: item.sha256 for item in frozen} == expected_hashes
    assert all(item.path.parent == tmp_path / "runtime-heads" for item in frozen)


def test_persisted_closed_loop_run_rejects_pending_probe_heads(
    tmp_path: Path,
) -> None:
    config = deepcopy(load_experiment_config())
    for item in config["visual_observer"]["probe"]["heads"]:
        item["sha256"] = None
        item["status"] = "pending_fixed_training"
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "experiment.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="frozen_selected"):
        run_stage_to_jsonl(
            experiment_root=tmp_path,
            stage_id="dev",
            output_path=tmp_path / "results.jsonl",
            observer=InvalidWallObserver(),
            roots_path=tmp_path / "not_reached.jsonl",
        )


def test_cli_run_passes_config_bound_head_paths_and_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = deepcopy(load_experiment_config())
    expected_hashes: dict[int, str] = {}
    for index, item in enumerate(
        config["visual_observer"]["probe"]["heads"],
        start=1,
    ):
        item["status"] = "frozen_selected"
        item["sha256"] = f"{index:064x}"
        expected_hashes[item["seed"]] = item["sha256"]
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "experiment.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    captured: dict = {}

    class FakeObserver:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        def validate_artifacts(self) -> None:
            captured["validated"] = True

    monkeypatch.setattr(cli_module, "VJEPAProbeObserver", FakeObserver)
    monkeypatch.setattr(
        cli_module,
        "run_stage_to_jsonl",
        lambda **kwargs: {"protocol_id": config["protocol_id"]},
    )
    monkeypatch.setattr(cli_module, "_print", lambda value: None)
    cli_module._cmd_run(
        SimpleNamespace(
            experiment_root=tmp_path,
            probe_head_dir=None,
            source_root="/runtime/vjepa",
            checkpoint="/runtime/model.pt",
            cache_dir="/runtime/cache",
            device="cpu",
            stage="dev",
            output="/runtime/results.jsonl",
            roots="/runtime/dev.jsonl",
            freeze_manifest=None,
            overwrite=False,
        )
    )
    assert captured["expected_probe_sha256"] == expected_hashes
    assert captured["probe_paths"] == {
        seed: tmp_path / "artifacts" / "probe_heads" / f"seed_{seed}.pt"
        for seed in expected_hashes
    }
    assert captured["validated"] is True


def test_config_rejects_claimed_hash_on_pending_probe() -> None:
    config = deepcopy(load_experiment_config())
    head = config["visual_observer"]["probe"]["heads"][0]
    head["status"] = "pending_fixed_training"
    head["sha256"] = "a" * 64
    with pytest.raises(ValueError, match="pending probe head"):
        validate_experiment_config(config)


def test_cli_accepts_repeatable_forbidden_root_files_and_has_no_replay() -> None:
    parser = build_parser()
    forbidden_args = [
        "--forbidden-root-file",
        "/tmp/v1-dev.jsonl",
        "--forbidden-root-file",
        "/tmp/v1-confirmation.jsonl",
    ]
    generated = parser.parse_args(
        [
            "generate",
            "--stage",
            "dev",
            "--scorer-only-dir",
            "/tmp/scorer",
            "--output",
            "/tmp/dev.jsonl",
            *forbidden_args,
        ]
    )
    expected = [
        "/tmp/v1-dev.jsonl",
        "/tmp/v1-confirmation.jsonl",
    ]
    assert generated.forbidden_root_file == expected
    audited = parser.parse_args(
        [
            "audit",
            "--stage",
            "dev",
            "--results",
            "/tmp/results.jsonl",
            *forbidden_args,
        ]
    )
    assert audited.forbidden_root_file == expected
    frozen = parser.parse_args(
        [
            "freeze",
            "--dev-results",
            "/tmp/results.jsonl",
            "--dev-roots",
            "/tmp/dev.jsonl",
            "--scorer-only-dir",
            "/tmp/scorer",
            *forbidden_args,
        ]
    )
    assert frozen.forbidden_root_file == expected
    assert "replay" not in parser._subparsers._group_actions[0].choices
