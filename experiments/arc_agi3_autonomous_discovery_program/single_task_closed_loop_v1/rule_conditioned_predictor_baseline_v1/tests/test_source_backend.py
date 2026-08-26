from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import switchdoor_predictor_baselines.cli as cli
from switchdoor_predictor_baselines.contracts import load_config
import switchdoor_predictor_baselines.source_backend as backend


ROOT_COUNT = 128
TRAJECTORY_COUNT = 1024
PAIR_COUNT = 512
SOURCE_RECEIPT_FIELDS = (
    "protocol_id",
    "config_sha256",
    "scientific_freeze_sha256",
    "confirmation_roots_sha256",
    "confirmation_frames_sha256",
    "confirmation_episodes_sha256",
    "feature_index_sha256",
)


class _ByteView:
    def __init__(self, value: str):
        self.value = value

    def tobytes(self, order: str = "C") -> bytes:
        assert order == "C"
        return self.value.encode("utf-8")


class _Tensor:
    def __init__(
        self,
        label: str,
        shape: tuple[int, ...],
        *,
        equal_branches: bool = False,
    ):
        self.label = label
        self.shape = shape
        self.dtype = "synthetic-float32"
        self.equal_branches = equal_branches

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key: object) -> _Tensor:
        if (
            self.equal_branches
            and isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[1], int)
        ):
            return _Tensor(f"{self.label}:shared-branch", (self.shape[0], 1))
        return _Tensor(f"{self.label}:selected", self.shape)

    def __sub__(self, other: _Tensor) -> _Tensor:
        return _Tensor(f"({self.label})-({other.label})", self.shape)

    def float(self) -> _Tensor:
        return self

    def cpu(self) -> _Tensor:
        return self

    def to(self, _device: str) -> _Tensor:
        return self

    def detach(self) -> _Tensor:
        return self

    def contiguous(self) -> _Tensor:
        return self

    def numpy(self) -> _ByteView:
        return _ByteView(self.label)

    def index_select(self, _dimension: int, rows: object) -> _Tensor:
        size = getattr(rows, "size", self.shape[0])
        return _Tensor(f"{self.label}:indexed", (int(size), *self.shape[1:]))


class _Index:
    def __init__(self, name: str, size: int):
        self.name = name
        self.size = size


class _FrameBank:
    def __getitem__(self, index: _Index) -> _Tensor:
        assert isinstance(index, _Index)
        return _Tensor(index.name, (index.size, 1))


class _RootIds(list[int]):
    def tolist(self) -> list[int]:
        return list(self)


class _Model:
    def __init__(self, identity: int):
        self.identity = identity
        self.devices: list[str] = []

    def to(self, device: str) -> _Model:
        self.devices.append(device)
        return self


class _FakeTorch:
    class cuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def empty_cache() -> None:
            raise AssertionError("CPU synthetic test must not empty a CUDA cache")

    @staticmethod
    def equal(left: _Tensor, right: _Tensor) -> bool:
        return left.label == right.label and left.shape == right.shape


def _source_receipt(config: dict[str, Any], source: str) -> dict[str, Any]:
    registered = config["sources"][source]
    return {field: registered[field] for field in SOURCE_RECEIPT_FIELDS}


def test_measure_j2b_executes_collapsed_frozen_forward_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config()
    baseline = config["baselines"]["single_step"]
    seeds = tuple(baseline["seeds"])
    collapsed_index = 2
    root = (tmp_path / "synthetic-j2b").resolve()
    j2a_root = root.parent / "synthetic-j2a"
    source_protocol = "switchdoor-j2a-real-action-v1"
    source_config = {
        "protocol_id": config["sources"]["j2b"]["protocol_id"],
        "models": {
            "checkpoint_seeds": list(seeds),
            "zero_shot_no_parameter_updates": True,
            "choose_best_seed": False,
            "source_protocol": source_protocol,
        },
        "data": {
            "root_count": ROOT_COUNT,
            "move_actions": list(baseline["move_order"]),
        },
        "evaluation": {
            "collapsed_action_index": collapsed_index,
            "strict_nearest_target_ties_are_invalid": True,
        },
        "dependencies": {"j2a_sibling": j2a_root.name},
    }
    data = SimpleNamespace(
        size=ROOT_COUNT,
        roots=[object() for _ in range(ROOT_COUNT)],
        root_ids=_RootIds(range(ROOT_COUNT)),
        frame_bank=_FrameBank(),
        targets=_Index("j2b-targets", ROOT_COUNT),
        current=_Index("j2b-current", ROOT_COUNT),
        directions=["synthetic-direction"] * ROOT_COUNT,
        rule_ids=["synthetic-rule"] * ROOT_COUNT,
    )
    prediction_calls: list[dict[str, Any]] = []
    loaded_models: list[_Model] = []

    def load_checkpoint_model(
        path: Path,
        _config: dict[str, Any],
        *,
        device: str,
        base: Path,
    ) -> tuple[_Model, dict[str, Any]]:
        assert device == "cpu"
        assert Path(base) == j2a_root
        seed = int(Path(path).stem.removeprefix("seed_"))
        model = _Model(seed)
        loaded_models.append(model)
        return model, {
            "protocol_id": source_protocol,
            "seed": seed,
            "history": False,
            "condition": "query_only",
            "selected_step": 3,
            "parameter_count": 11,
            "residual_scale": 1.5,
        }

    def predict_quartets(model: _Model, _data: object, **kwargs: Any) -> _Tensor:
        output = _Tensor(
            f"collapsed-forward-{model.identity}",
            (ROOT_COUNT, 4, 1),
            equal_branches=True,
        )
        prediction_calls.append({"model": model, "output": output, **kwargs})
        return output

    metric_calls: list[dict[str, Any]] = []

    def four_move_metrics(*args: object, **kwargs: Any) -> dict[str, Any]:
        metric_calls.append({"args": args, "kwargs": kwargs})
        return {
            "root_count": ROOT_COUNT,
            "action_quartet_count": ROOT_COUNT,
            "strict_nearest_target_root_values": [0.75] * ROOT_COUNT,
        }

    training = SimpleNamespace(load_checkpoint_model=load_checkpoint_model)
    modules = {
        "torch": _FakeTorch,
        "switchdoor_j2b.dataset": SimpleNamespace(
            load_confirmation=lambda **_kwargs: data
        ),
        "switchdoor_j2b.dependency": SimpleNamespace(
            bootstrap_j2a=lambda _root: {
                "root": j2a_root,
                "training": training,
            }
        ),
        "switchdoor_j2b.evaluation": SimpleNamespace(
            predict_quartets=predict_quartets
        ),
        "switchdoor_j2b.metrics": SimpleNamespace(
            four_move_metrics=four_move_metrics
        ),
    }

    monkeypatch.setattr(
        backend,
        "_source_identity",
        lambda *_args, **_kwargs: (
            source_config,
            _source_receipt(config, "j2b"),
        ),
    )
    monkeypatch.setattr(backend, "_install_source", lambda *_args: None)
    monkeypatch.setattr(backend, "_verify_dependency_runtime", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(backend, "_require_module_source", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        backend,
        "_load_json",
        lambda path: (
            {"j2a_freeze_sha256": "synthetic-freeze"}
            if Path(path).name == "DEPENDENCY_SNAPSHOT.json"
            else {"protocol_id": source_protocol}
        ),
    )
    checkpoint_hashes = baseline["checkpoint_sha256_by_seed"]

    def fake_file_sha256(path: Path) -> str:
        seed = int(Path(path).stem.removeprefix("seed_"))
        return checkpoint_hashes[str(seed)]

    monkeypatch.setattr(backend, "_file_sha256", fake_file_sha256)
    monkeypatch.setattr(
        backend,
        "importlib",
        SimpleNamespace(import_module=lambda name: modules[name]),
    )

    evidence = backend.measure_j2b(root, config, device="cpu", batch_size=19)

    assert evidence["source"] == "j2b"
    assert evidence["historical_results_used"] is False
    assert evidence["parameter_updates"] == 0
    assert evidence["source_receipt"] == _source_receipt(config, "j2b")
    repeats = evidence["repeats"]
    assert len(repeats) == len(prediction_calls) == len(metric_calls) == 3
    assert all(type(item["identity"]) is int for item in repeats)
    assert tuple(item["identity"] for item in repeats) == seeds
    assert loaded_models == [call["model"] for call in prediction_calls]
    for repeat, call in zip(repeats, prediction_calls, strict=True):
        assert call["history"] is False
        assert call["branch_action_indices"] == (collapsed_index,) * 4
        assert call["batch_size"] == 19
        assert repeat["checkpoint_sha256"] == checkpoint_hashes[
            str(repeat["identity"])
        ]
        assert repeat["checkpoint_receipt"]["sha256"] == repeat[
            "checkpoint_sha256"
        ]
        assert repeat["checkpoint_receipt"]["history"] is False
        assert repeat["checkpoint_receipt"]["condition"] == "query_only"
        assert len(repeat["root_order"]) == len(repeat["root_values"]) == ROOT_COUNT


def test_measure_j2h_executes_real_masked_q1_to_masked_q2_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config()
    baseline = config["baselines"]["two_step"]
    lineages = tuple(baseline["lineages"])
    root = (tmp_path / "synthetic-j2h").resolve()
    j2f_root = root.parent / "synthetic-j2f"
    j2a_root = root.parent / "synthetic-j2a"
    repair_protocol = config["sources"]["j2h"]["repair_protocol_id"]
    source_config = {
        "protocol_id": config["sources"]["j2h"]["protocol_id"],
        "dependencies": {
            "j2f_protocol_id": repair_protocol,
            "j2f_sibling": j2f_root.name,
        },
        "conditions": {
            "lineages": [
                {
                    "repair_seed": baseline["repair_seed_by_lineage"][str(lineage)],
                    "parent_j2a_seed": baseline["parent_seed_by_lineage"][str(lineage)],
                }
                for lineage in lineages
            ]
        },
        "data": {
            "root_counts": {"confirmation": ROOT_COUNT},
            "trajectories_per_root": 8,
            "contrast_pairs_per_root": 4,
            "move_actions": list(config["baselines"]["single_step"]["move_order"]),
        },
    }
    moves = list(config["baselines"]["single_step"]["move_order"])
    assigned_moves = [moves[index % len(moves)] for index in range(TRAJECTORY_COUNT)]
    root_ids = [
        f"synthetic-root-{root:03d}"
        for root in range(ROOT_COUNT)
        for _ in range(8)
    ]
    pair_root_ids = [
        f"synthetic-root-{root:03d}"
        for root in range(ROOT_COUNT)
        for _ in range(4)
    ]
    data = backend._J2HData(
        frame_bank=_FrameBank(),
        support_before=_Index("support-before", TRAJECTORY_COUNT),
        support_after=_Index("support-after", TRAJECTORY_COUNT),
        q0=_Index("q0", TRAJECTORY_COUNT),
        q1=_Index("true-q1", TRAJECTORY_COUNT),
        q2=_Index("true-q2", TRAJECTORY_COUNT),
        move_actions=assigned_moves,
        root_ids=root_ids,
        pair_pass_rows=_Index("pair-pass", PAIR_COUNT),
        pair_block_rows=_Index("pair-block", PAIR_COUNT),
        pair_root_ids=pair_root_ids,
    )
    loaded: list[dict[str, Any]] = []
    prediction_calls: list[dict[str, Any]] = []
    calls_per_model: dict[_Model, int] = {}

    def load_model(path: Path, **kwargs: Any) -> tuple[_Model, dict[str, Any]]:
        seed = int(Path(path).stem.removeprefix("seed_"))
        model = _Model(seed)
        loaded.append({"model": model, "path": Path(path), "kwargs": kwargs})
        return model, {
            "protocol_id": repair_protocol,
            "seed": seed,
            "parent_j2a_seed": kwargs["expected_parent"],
            "history": True,
            "condition": "history",
            "selected_step": 5,
            "parameter_count": 13,
            "residual_scale": 2.0,
        }

    def predict(model: _Model, **kwargs: Any) -> _Tensor:
        stage = calls_per_model.get(model, 0)
        calls_per_model[model] = stage + 1
        if stage == 0:
            output = _Tensor(
                f"actual-masked-q1-{model.identity}",
                (TRAJECTORY_COUNT, 1),
            )
        elif stage == 1:
            output = _Tensor(
                f"masked-q2-{model.identity}",
                (TRAJECTORY_COUNT, 1),
            )
        else:
            raise AssertionError("each lineage must execute exactly two predictions")
        prediction_calls.append({"model": model, "output": output, **kwargs})
        return output

    score_calls: list[dict[str, Any]] = []

    def paired_increment_metrics(*args: object, **kwargs: Any) -> dict[str, Any]:
        score_index = len(score_calls)
        score_calls.append({"args": args, "kwargs": kwargs})
        return {
            "root_count": ROOT_COUNT,
            "pair_count": PAIR_COUNT,
            "root_order": [
                f"synthetic-root-{root:03d}" for root in range(ROOT_COUNT)
            ],
            "root_assignment_values": [0.50 + score_index * 0.125] * ROOT_COUNT,
        }

    evaluation = SimpleNamespace(
        _action_mapping=lambda _root: {
            "move_up": 0,
            "move_down": 1,
            "move_left": 2,
            "move_right": 3,
            "interact": 4,
        },
        _load_model=load_model,
        _predict=predict,
    )
    modules = {
        "torch": _FakeTorch,
        "numpy": SimpleNamespace(),
        "switchdoor_j2h.evaluation": evaluation,
        "switchdoor_j2h.metrics": SimpleNamespace(
            paired_increment_metrics=paired_increment_metrics
        ),
    }
    monkeypatch.setattr(
        backend,
        "_source_identity",
        lambda *_args, **_kwargs: (
            source_config,
            _source_receipt(config, "j2h"),
        ),
    )
    monkeypatch.setattr(backend, "_install_source", lambda *_args: None)
    monkeypatch.setattr(backend, "_require_module_source", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(backend, "_verify_dependency_runtime", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(backend, "_load_j2h_data", lambda *_args, **_kwargs: data)

    def fake_load_json(path: Path) -> dict[str, Any]:
        source = Path(path)
        if source == root / "SCIENTIFIC_FREEZE.json":
            return {"j2f_scientific_freeze_sha256": "synthetic-j2f-freeze"}
        if source == j2f_root / "config/experiment.json":
            return {"dependencies": {"j2a_sibling": j2a_root.name}}
        if source == j2f_root / "artifacts/DEPENDENCY_SNAPSHOT.json":
            return {"j2a_scientific_freeze_sha256": "synthetic-j2a-freeze"}
        raise AssertionError(f"unexpected JSON input: {source}")

    monkeypatch.setattr(backend, "_load_json", fake_load_json)
    repair_to_lineage = {
        int(seed): str(lineage)
        for lineage, seed in baseline["repair_seed_by_lineage"].items()
    }

    def fake_file_sha256(path: Path) -> str:
        seed = int(Path(path).stem.removeprefix("seed_"))
        return baseline["checkpoint_sha256_by_lineage"][repair_to_lineage[seed]]

    monkeypatch.setattr(backend, "_file_sha256", fake_file_sha256)
    monkeypatch.setattr(
        backend,
        "importlib",
        SimpleNamespace(import_module=lambda name: modules[name]),
    )

    evidence = backend.measure_j2h(root, config, device="cpu", batch_size=23)

    assert evidence["source"] == "j2h"
    assert evidence["historical_results_used"] is False
    assert evidence["parameter_updates"] == 0
    assert evidence["source_receipt"] == _source_receipt(config, "j2h")
    repeats = evidence["repeats"]
    assert len(repeats) == len(loaded) == len(score_calls) == 3
    assert len(prediction_calls) == 6
    assert all(type(item["identity"]) is int for item in repeats)
    assert tuple(item["identity"] for item in repeats) == lineages
    for index, repeat in enumerate(repeats):
        first = prediction_calls[index * 2]
        second = prediction_calls[index * 2 + 1]
        assert first["model"] is second["model"] is loaded[index]["model"]
        assert first["history"] is False
        assert second["history"] is False
        assert first["actions"] == ["interact"] * TRAJECTORY_COUNT
        assert second["actions"] is assigned_moves
        assert second["current"] is first["output"]
        assert first["residual_scale"] == second["residual_scale"] == 2.0
        assert first["batch_size"] == second["batch_size"] == 23
        assert repeat["checkpoint_receipt"]["sha256"] == repeat[
            "checkpoint_sha256"
        ]
        assert repeat["checkpoint_receipt"]["history"] is True
        assert repeat["checkpoint_receipt"]["condition"] == "history"
        assert len(repeat["root_order"]) == len(repeat["root_values"]) == ROOT_COUNT
        assert all(0.0 <= value <= 1.0 for value in repeat["root_values"])
    assert all(
        call["kwargs"]["metric_label"]
        == "second_step_increment_pass_block_contrast"
        for call in score_calls
    )
    assert all(call["args"][-1] is pair_root_ids for call in score_calls)


@pytest.mark.parametrize("linked_output", ("result-json", "output"))
def test_cli_rejects_symbolic_link_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    linked_output: str,
) -> None:
    def forbidden_backend(*_args: object, **_kwargs: object) -> dict[str, Any]:
        raise AssertionError("backend must not run when an output is a symlink")

    monkeypatch.setattr(cli, "measure_baselines", forbidden_backend)
    j2b_root = tmp_path / "synthetic-j2b-source"
    j2h_root = tmp_path / "synthetic-j2h-source"
    j2b_root.mkdir()
    j2h_root.mkdir()
    target = tmp_path / f"protected-{linked_output}.txt"
    target.write_text("preserve me\n", encoding="utf-8")
    linked = tmp_path / f"linked-{linked_output}"
    linked.symlink_to(target)
    result_json = linked if linked_output == "result-json" else tmp_path / "result.json"
    output = linked if linked_output == "output" else tmp_path / "result.md"

    with pytest.raises(SystemExit, match="symbolic links"):
        cli.main(
            [
                "measure",
                "--j2b-root",
                str(j2b_root),
                "--j2h-root",
                str(j2h_root),
                "--result-json",
                str(result_json),
                "--output",
                str(output),
            ]
        )

    assert linked.is_symlink()
    assert target.read_text(encoding="utf-8") == "preserve me\n"
