from __future__ import annotations

import json
import shutil
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from j62_factor_balanced.common import ContractError, write_json
from j62_factor_balanced.config import load_config
from j62_factor_balanced.data import (
    DataError,
    _load_prior_exclusions,
    _neutral_position_selector,
    audit_prepared,
    prepare_data,
    read_jsonl,
    verify_data_receipt,
)
from j62_factor_balanced.domain import build_roots, stage_a_neutral_state
from j62_factor_balanced.latent import (
    FEATURE_CONTRACT_NAME,
    extract_features,
    feature_contract,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "experiment.json"


@pytest.fixture(scope="module")
def smoke_data(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    config = load_config(CONFIG)
    output = tmp_path_factory.mktemp("j62_data") / "prepared"
    prepare_data(output, config=config, roots_per_partition=1)
    return output, config


def test_neutral_stage_a_observations_are_audited_and_not_rule_history(
    smoke_data: tuple[Path, dict],
) -> None:
    data_dir, config = smoke_data
    audit = audit_prepared(data_dir, config, formal=False)
    assert audit["stage_a_only_neutral_frames"] == 2
    targets = read_jsonl(data_dir / "private" / "state_targets.jsonl")
    neutral = [
        row
        for row in targets
        if any("stage_a_neutral" in roles for roles in row["roles_by_root"].values())
    ]
    assert Counter(row["split"] for row in neutral) == {"train": 1, "dev": 1}
    assert all(row["target"]["agent_on_switch"] == "none" for row in neutral)
    history_ids = {
        frame_id
        for split in ("train", "dev", "confirmation")
        for row in read_jsonl(data_dir / "public" / f"{split}.jsonl")
        for frame_id in row["history"]["frame_ids"]
    }
    assert not ({row["frame_id"] for row in neutral} & history_ids)


def test_neutral_positions_are_root_seeded_instead_of_fixed() -> None:
    config = load_config(CONFIG)
    roots = build_roots(config, roots_per_partition=16)
    positions = {
        (
            state.agent.row,
            state.agent.col,
        )
        for root in roots
        if root.split in {"train", "dev"}
        for state in [
            stage_a_neutral_state(
                root.spec,
                0,
                position_selector=_neutral_position_selector(config, root.root_id),
            )
        ]
    }
    assert len(positions) >= 8


def test_receipt_rejects_changed_data_contract_and_corrupt_provenance(
    smoke_data: tuple[Path, dict], tmp_path: Path
) -> None:
    data_dir, config = smoke_data
    changed = deepcopy(config)
    changed["data"]["seeds"]["j62_train"] += 1
    with pytest.raises(DataError, match="data receipt identity"):
        verify_data_receipt(data_dir, changed, formal=False)

    corrupted = tmp_path / "corrupted"
    shutil.copytree(data_dir, corrupted)
    target_path = corrupted / "private" / "state_targets.jsonl"
    rows = read_jsonl(target_path)
    rows[0]["root_ids"] = ["bogus-root"]
    rows[0]["roles_by_root"] = {"bogus-root": ["history"]}
    target_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    with pytest.raises(DataError, match="provenance differs"):
        audit_prepared(corrupted, config, formal=False)


def test_formal_prior_exclusion_rejects_smoke_receipt(
    smoke_data: tuple[Path, dict],
) -> None:
    data_dir, config = smoke_data
    with pytest.raises(DataError, match="complete formal prior audit"):
        _load_prior_exclusions(
            [data_dir],
            required_protocol_ids=[config["protocol_id"]],
            formal=True,
        )


def test_unindexed_latents_are_reencoded_not_trusted(
    smoke_data: tuple[Path, dict], tmp_path: Path
) -> None:
    data_dir, config = smoke_data
    cache = tmp_path / "latent"
    cache.mkdir()
    contract = feature_contract(config)
    write_json(cache / FEATURE_CONTRACT_NAME, contract)
    frames = read_jsonl(data_dir / "encoder_only" / "frames.jsonl")
    for row in frames:
        np.save(
            cache / f"{row['frame_id']}.npy",
            np.zeros((49, 768), dtype=np.float16),
            allow_pickle=False,
        )

    class FakeEncoder:
        def __init__(self) -> None:
            from j62_factor_balanced.common import sha256_json

            self.calls = 0
            self.metadata = {
                "model_id": contract["model_id"],
                "source_commit": contract["source_commit"],
                "checkpoint_sha256": contract["checkpoint_sha256"],
                "checkpoint_key": contract["checkpoint_key"],
                "frozen": True,
                "feature_contract": contract,
                "feature_contract_sha256": sha256_json(contract),
            }

        def encode(self, paths):
            self.calls += 1
            return np.ones((len(paths), 49, 768), dtype=np.float32)

    encoder = FakeEncoder()
    report = extract_features(
        data_dir,
        cache,
        encoder_factory=lambda **_: encoder,
        batch_size=8,
        config=config,
    )
    assert encoder.calls > 0
    assert report["complete_coverage"] is True
    first = np.load(cache / f"{frames[0]['frame_id']}.npy", allow_pickle=False)
    assert np.all(first == np.float16(1.0))
    with pytest.raises(ContractError):
        # A post-index mutation must still be rejected.
        np.save(
            cache / f"{frames[0]['frame_id']}.npy",
            np.zeros((49, 768), dtype=np.float16),
            allow_pickle=False,
        )
        from j62_factor_balanced.latent import verify_features

        verify_features(data_dir, cache, config)
