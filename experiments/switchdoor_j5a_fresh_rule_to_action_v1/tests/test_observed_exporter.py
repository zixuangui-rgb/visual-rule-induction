from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import random
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from j5_rule_to_action.common import (
    ContractError,
    read_json,
    read_jsonl,
    sha256_file,
    write_jsonl,
)
from j5_rule_to_action.config import (
    OBSERVED_FRONTEND_BINDING_PREFIX,
    observed_frontend_spec_sha256,
    validate_config,
)
from j5_rule_to_action.evidence import load_evidence
from j5_rule_to_action.observed_exporter import (
    OBSERVED_SOURCE,
    build_j4c_parity_receipt,
    build_observed_bundle,
    check_j4c_parity,
    export_observed_evidence,
    validate_formal_j4c_parity_receipt,
    validate_j4c_public_source,
)
from j5_rule_to_action.vjepa_observer import (
    ArtifactIdentityError,
    FEATURE_CACHE_CONTRACT_NAME,
    FeatureCacheError,
    PROBE_SEEDS,
    VISUAL_CONDITION_ID,
    ObserverContractError,
    VJEPAProbeObserver,
)


PACKAGE = Path(__file__).resolve().parents[1]
J4C_PACKAGE = PACKAGE.parent / "switchdoor_j4c_evidence_path_comparison_v1"
PUBLIC_ROOT = PACKAGE / "data" / "public"
DEV_SAMPLES = PUBLIC_ROOT / "development_samples.jsonl"


def _one_public_row(tmp_path: Path) -> tuple[Path, dict]:
    row = read_jsonl(DEV_SAMPLES)[0]
    path = tmp_path / "one_sample.jsonl"
    write_jsonl(path, [row])
    return path, row


def _state(seed: int, *, red_open: int, blue_open: int) -> dict[str, int]:
    probe_index = PROBE_SEEDS.index(seed)
    red_switch = 7 + 4 * probe_index
    return {
        "agent_position": red_switch,
        "red_switch_position": red_switch,
        "blue_switch_position": red_switch + 1,
        "red_door_position": red_switch + 2,
        "red_door_state": red_open,
        "blue_door_position": red_switch + 3,
        "blue_door_state": blue_open,
    }


class FakeObserver:
    def __init__(self, row: dict, *, wrong_reported_hash: bool = False) -> None:
        direct = row["paths"]["direct_rgb_public_input"]["payload"]
        frames = direct["support_history"]["frames"]
        self.door_states: dict[str, tuple[int, int]] = {}
        for t, frame in enumerate(frames):
            # Repeated pixels must produce repeated states.  The bundled first
            # sample has H0 == H2, matching this close/open/close test trace.
            self.door_states[frame["png_sha256"]] = (1 if t == 1 else 0, 0)
        self.called_hashes: list[str] = []
        self.wrong_reported_hash = wrong_reported_hash

    def predict_with_metadata(self, image: Path) -> dict:
        digest = sha256_file(image)
        self.called_hashes.append(digest)
        red, blue = self.door_states[digest]
        return {
            "png_sha256": "0" * 64 if self.wrong_reported_hash else digest,
            "cache_hit": False,
            "visual_condition_id": VISUAL_CONDITION_ID,
            "predictions": {
                seed: _state(seed, red_open=red, blue_open=blue)
                for seed in PROBE_SEEDS
            },
        }


def _direct(row: dict) -> dict:
    return row["paths"]["direct_rgb_public_input"]["payload"]


def test_export_observes_only_h0_h1_h2_and_matches_j5_contract(
    tmp_path: Path,
) -> None:
    sample_path, row = _one_public_row(tmp_path)
    observer = FakeObserver(row)
    output = tmp_path / "observed.jsonl"
    summary = export_observed_evidence(
        public_sample_path=sample_path,
        public_data_root=PUBLIC_ROOT,
        output_path=output,
        observer=observer,
        frontend_binding_id="j4c-observed-test-binding",
    )

    direct = _direct(row)
    support_hashes = [
        frame["png_sha256"] for frame in direct["support_history"]["frames"]
    ]
    q0_hash = direct["query_context"]["current_frame"]["png_sha256"]
    assert observer.called_hashes == support_hashes
    assert q0_hash not in observer.called_hashes
    assert summary == {
        "path_id": "structured_observed_support",
        "frontend_binding_id": "j4c-observed-test-binding",
        "sample_count": 1,
        "observer_records_per_sample": 3,
        "support_observations": 3,
        "unique_support_pngs": len(set(support_hashes)),
        "q0_pixels_observed": 0,
    }

    evidence_row = read_jsonl(output)[0]
    assert evidence_row["source_frame_sha256"] == support_hashes
    assert evidence_row["payload"]["source"] == "anonymous_low_level_readings"
    assert "scorer_only" not in output.read_text(encoding="utf-8").lower()
    loaded = load_evidence(
        output,
        expected_samples={row["sample_id"]: row},
        path_id="structured_observed_support",
        frontend_binding_id="j4c-observed-test-binding",
    )
    assert set(loaded) == {row["sample_id"]}

    expected_order = list(PROBE_SEEDS)
    digest = hashlib.sha256(f"{q0_hash}|{OBSERVED_SOURCE}".encode()).digest()
    random.Random(int.from_bytes(digest[:8], "big")).shuffle(expected_order)
    actual_red_switch_positions = [
        record["scene"]["red_switch_cell"][0] * 7
        + record["scene"]["red_switch_cell"][1]
        for record in evidence_row["payload"]["observer_records"]
    ]
    assert actual_red_switch_positions == [
        _state(seed, red_open=0, blue_open=0)["red_switch_position"]
        for seed in expected_order
    ]


def test_q0_pixels_are_not_opened_or_observed(tmp_path: Path) -> None:
    sample_path, row = _one_public_row(tmp_path)
    changed = copy.deepcopy(row)
    changed["paths"]["direct_rgb_public_input"]["payload"]["query_context"][
        "current_frame"
    ]["image_path"] = "images/intentionally-not-present.png"
    write_jsonl(sample_path, [changed])
    observer = FakeObserver(changed)

    export_observed_evidence(
        public_sample_path=sample_path,
        public_data_root=PUBLIC_ROOT,
        output_path=tmp_path / "observed.jsonl",
        observer=observer,
        frontend_binding_id="binding",
    )
    assert len(observer.called_hashes) == 3


def test_export_rejects_png_tampering_and_scorer_only_fields(
    tmp_path: Path,
) -> None:
    sample_path, row = _one_public_row(tmp_path)
    tampered = copy.deepcopy(row)
    frame = _direct(tampered)["support_history"]["frames"][0]
    frame["frame_id"] = frame["png_sha256"] = "0" * 64
    write_jsonl(sample_path, [tampered])
    with pytest.raises(ContractError, match="source PNG SHA-256 differs"):
        export_observed_evidence(
            public_sample_path=sample_path,
            public_data_root=PUBLIC_ROOT,
            output_path=tmp_path / "tampered.jsonl",
            observer=FakeObserver(row),
            frontend_binding_id="binding",
        )

    leaked = copy.deepcopy(row)
    leaked["gold_rule_scorer_only"] = "C0"
    write_jsonl(sample_path, [leaked])
    with pytest.raises(ContractError, match="scorer-only field"):
        export_observed_evidence(
            public_sample_path=sample_path,
            public_data_root=PUBLIC_ROOT,
            output_path=tmp_path / "leaked.jsonl",
            observer=FakeObserver(row),
            frontend_binding_id="binding",
        )


def test_export_rejects_observer_that_reports_wrong_png_identity(
    tmp_path: Path,
) -> None:
    sample_path, row = _one_public_row(tmp_path)
    with pytest.raises(ContractError, match="reported the wrong PNG identity"):
        export_observed_evidence(
            public_sample_path=sample_path,
            public_data_root=PUBLIC_ROOT,
            output_path=tmp_path / "wrong.jsonl",
            observer=FakeObserver(row, wrong_reported_hash=True),
            frontend_binding_id="binding",
        )


def test_j4c_parity_check_uses_public_reference_and_detects_drift(
    tmp_path: Path,
) -> None:
    _, row = _one_public_row(tmp_path)
    observer = FakeObserver(row)
    direct = _direct(row)
    by_seed = {seed: [] for seed in PROBE_SEEDS}
    for frame in direct["support_history"]["frames"]:
        red, blue = observer.door_states[frame["png_sha256"]]
        for seed in PROBE_SEEDS:
            by_seed[seed].append(_state(seed, red_open=red, blue_open=blue))
    reference = build_observed_bundle(
        by_seed,
        q0_order_key=direct["query_context"]["current_frame"]["frame_id"],
    )
    j4c_row = copy.deepcopy(row)
    j4c_row["root_id"] = "parity-root"
    j4c_row["provenance"] = {"source_split": "test"}
    j4c_row["paths"]["structured_observed_support"] = {"payload": reference}
    parity_path = tmp_path / "j4c.jsonl"
    write_jsonl(parity_path, [j4c_row])

    result = check_j4c_parity(
        j4c_aligned_sample_path=parity_path,
        j4c_public_data_root=PUBLIC_ROOT,
        observer=FakeObserver(row),
    )
    assert result == {
        "path_id": "structured_observed_support",
        "checked_samples": 1,
        "exact_payload_matches": 1,
        "valid": True,
    }

    drifted = copy.deepcopy(j4c_row)
    drifted["paths"]["structured_observed_support"]["payload"][
        "observer_records"
    ][0]["trajectory"][0]["doors"]["red"] = "open"
    write_jsonl(parity_path, [drifted])
    with pytest.raises(ContractError, match="J4C observed parity failed"):
        check_j4c_parity(
            j4c_aligned_sample_path=parity_path,
            j4c_public_data_root=PUBLIC_ROOT,
            observer=FakeObserver(row),
        )


def test_j4c_full_parity_requires_exact_unique_denominator(tmp_path: Path) -> None:
    _, row = _one_public_row(tmp_path)
    duplicate_path = tmp_path / "duplicate.jsonl"
    write_jsonl(duplicate_path, [row, copy.deepcopy(row)])
    with pytest.raises(ContractError, match="unique and non-empty"):
        check_j4c_parity(
            j4c_aligned_sample_path=duplicate_path,
            j4c_public_data_root=PUBLIC_ROOT,
            observer=FakeObserver(row),
        )

    one_path = tmp_path / "one.jsonl"
    write_jsonl(one_path, [row])
    with pytest.raises(ContractError, match="denominator differs"):
        check_j4c_parity(
            j4c_aligned_sample_path=one_path,
            j4c_public_data_root=PUBLIC_ROOT,
            observer=FakeObserver(row),
            expected_sample_count=256,
        )


def _frozen_config() -> dict:
    config = copy.deepcopy(read_json(PACKAGE / "config/experiment.json"))
    selection = config["j4c_selection"]
    spec_sha256 = observed_frontend_spec_sha256(selection)
    assert spec_sha256 is not None
    config["status"] = "frozen_for_formal_run"
    selection["source_result_receipt"] = {
        "schema_version": 1,
        "protocol_id": "switchdoor-j4c-evidence-path-comparison-v1",
        "report_sha256": "3" * 64,
        "selection_metric": "root_macro_full_rule_exact",
        "candidate_point_estimates": {
            "structured_observed_support": 227 / 256,
            "structured_predicted_query": 211 / 256,
        },
        "selection_rule": (
            "higher_candidate_point_estimate_else_registered_exact_tie_fallback"
        ),
        "selected_structured_path": "structured_observed_support",
    }
    selection["structured_frontend_binding"] = {
        "schema_version": 1,
        "path_id": "structured_observed_support",
        "binding_id": OBSERVED_FRONTEND_BINDING_PREFIX + spec_sha256,
        "spec_sha256": spec_sha256,
        "source_j4c_report_sha256": "3" * 64,
    }
    config["model_run"]["activation_status"] = "frozen_for_formal_run"
    validate_config(config, require_frozen=True)
    return config


def test_formal_parity_receipt_binds_frontend_and_j4c_report(tmp_path: Path) -> None:
    j4c = tmp_path / "j4c"
    (j4c / "data/public").mkdir(parents=True)
    shutil.copyfile(
        J4C_PACKAGE / "data/source_receipt.json",
        j4c / "data/source_receipt.json",
    )
    for name in ("aligned_samples.jsonl", "frames.jsonl"):
        shutil.copyfile(
            J4C_PACKAGE / "data/public" / name,
            j4c / "data/public" / name,
        )
    aligned = j4c / "data/public/aligned_samples.jsonl"
    config = _frozen_config()
    expected_source_receipt_sha256 = str(
        config["j4c_selection"]["source_data_receipt_sha256"]
    )
    assert (
        validate_j4c_public_source(
            j4c,
            expected_receipt_sha256=expected_source_receipt_sha256,
        )["valid"]
        is True
    )
    with pytest.raises(ContractError, match="source receipt SHA-256 differs"):
        validate_j4c_public_source(
            j4c,
            expected_receipt_sha256="0" * 64,
        )
    receipt = build_j4c_parity_receipt(
        parity_result={
            "path_id": "structured_observed_support",
            "checked_samples": 256,
            "exact_payload_matches": 256,
            "valid": True,
        },
        j4c_package=j4c,
        config=config,
        formal_full_parity=True,
    )
    receipt_path = tmp_path / "parity_receipt.json"
    from j5_rule_to_action.common import write_json

    write_json(receipt_path, receipt)
    validated = validate_formal_j4c_parity_receipt(
        receipt_path,
        config=config,
        j4c_package=j4c,
    )
    assert validated["checked_samples"] == 256
    assert validated["source_j4c_report_sha256"] == "3" * 64

    drifted = copy.deepcopy(receipt)
    drifted["frontend_binding_id"] = "wrong"
    write_json(receipt_path, drifted)
    with pytest.raises(ContractError, match="receipt identity differs"):
        validate_formal_j4c_parity_receipt(
            receipt_path,
            config=config,
            j4c_package=j4c,
        )

    write_json(receipt_path, receipt)
    write_jsonl(
        aligned,
        [{"sample_id": f"other_{index:03d}"} for index in range(256)],
    )
    with pytest.raises(ContractError, match="source receipt identity differs"):
        validate_formal_j4c_parity_receipt(
            receipt_path,
            config=config,
            j4c_package=j4c,
        )


def test_vjepa_constructor_requires_all_three_probe_hashes(tmp_path: Path) -> None:
    with pytest.raises(ObserverContractError, match="exactly seeds"):
        VJEPAProbeObserver(
            source_root=tmp_path,
            checkpoint_path=tmp_path / "encoder.pt",
            cache_dir=tmp_path / "cache",
            probe_paths={seed: tmp_path / f"{seed}.pt" for seed in PROBE_SEEDS},
            expected_probe_sha256={PROBE_SEEDS[0]: "0" * 64},
        )


def _cache_observer(tmp_path: Path, *, checkpoint_sha256: str) -> VJEPAProbeObserver:
    return VJEPAProbeObserver(
        source_root=tmp_path / "source",
        checkpoint_path=tmp_path / "encoder.pt",
        cache_dir=tmp_path / "cache",
        probe_paths={seed: tmp_path / f"{seed}.pt" for seed in PROBE_SEEDS},
        expected_checkpoint_sha256=checkpoint_sha256,
        expected_probe_sha256={seed: "0" * 64 for seed in PROBE_SEEDS},
    )


def test_feature_cache_namespace_and_sidecar_bind_encoder_identity(
    tmp_path: Path,
) -> None:
    first = _cache_observer(tmp_path, checkpoint_sha256="1" * 64)
    second = _cache_observer(tmp_path, checkpoint_sha256="2" * 64)
    assert first.cache_namespace != second.cache_namespace

    first._ensure_feature_cache_contract()
    second._ensure_feature_cache_contract()
    first_contract = (
        first.cache_dir / first.cache_namespace / FEATURE_CACHE_CONTRACT_NAME
    )
    second_contract = (
        second.cache_dir / second.cache_namespace / FEATURE_CACHE_CONTRACT_NAME
    )
    assert first_contract.is_file()
    assert second_contract.is_file()
    assert first.feature_cache_contract()["encoder"]["checkpoint_sha256"] == (
        "1" * 64
    )

    first_contract.write_text("{}\n", encoding="utf-8")
    with pytest.raises(FeatureCacheError, match="contract differs"):
        first._ensure_feature_cache_contract()


def test_feature_cache_rejects_legacy_unbound_features(tmp_path: Path) -> None:
    observer = _cache_observer(tmp_path, checkpoint_sha256="1" * 64)
    namespace = observer.cache_dir / observer.cache_namespace
    namespace.mkdir(parents=True)
    (namespace / f"{'0' * 64}.npy").write_bytes(b"not-a-bound-feature")
    with pytest.raises(FeatureCacheError, match="legacy cached features"):
        observer._ensure_feature_cache_contract()


def test_loaded_vjepa_dependency_cleanliness_covers_imported_src_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "vjepa"
    relative_paths = {
        "app.vjepa_2_1.models.vision_transformer": (
            "app/vjepa_2_1/models/vision_transformer.py"
        ),
        "src.masks.utils": "src/masks/utils.py",
        "src.utils.tensors": "src/utils/tensors.py",
    }
    for module_name, relative in relative_paths.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {module_name}\n", encoding="utf-8")
        monkeypatch.setitem(sys.modules, module_name, SimpleNamespace(__file__=str(path)))
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=J5 Test",
            "-c",
            "user.email=j5@example.invalid",
            "commit",
            "-q",
            "-m",
            "fixture",
        ],
        check=True,
    )
    observer = _cache_observer(tmp_path, checkpoint_sha256="1" * 64)
    observer._assert_loaded_source_modules_clean(source.resolve())

    (source / "src/utils/tensors.py").write_text("# drift\n", encoding="utf-8")
    with pytest.raises(ArtifactIdentityError, match="differs from the frozen commit"):
        observer._assert_loaded_source_modules_clean(source.resolve())
